//! Look and LUT packs: a library of folders ("packs") of .cube LUTs and
//! .facetlook looks. Packs come in as a folder, a .zip or loose files and
//! are copied into the library. Organising is by pack, favourites, search,
//! renaming and deleting. Each LUT remembers the colour space it expects.
//! An item becomes ordinary layers, so applying or previewing one never
//! changes anything else.

use crate::presets::{Preset, EXTENSION as LOOK_EXT};
use facet_core::grade::{Layer, LutOp, LutSpace, Operation};
use facet_core::lut::Lut;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

const META: &str = "library.json";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ItemKind {
    Lut,
    Look,
}

impl ItemKind {
    fn of(path: &Path) -> Option<ItemKind> {
        match path.extension()?.to_str()?.to_ascii_lowercase().as_str() {
            "cube" => Some(ItemKind::Lut),
            e if e == LOOK_EXT => Some(ItemKind::Look),
            _ => None,
        }
    }
}

/// One LUT or look. `id` is its path relative to the library root, with
/// `/` separators: "Pack/sub/Name.cube".
#[derive(Clone, Debug, PartialEq)]
pub struct Item {
    pub id: String,
    pub pack: String,
    pub name: String,
    pub kind: ItemKind,
    pub path: PathBuf,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
struct Meta {
    favourites: BTreeSet<String>,
    lut_space: BTreeMap<String, LutSpace>,
}

pub struct Library {
    pub root: PathBuf,
    pub packs: Vec<String>,
    pub items: Vec<Item>,
    meta: Meta,
    /// Parsed items, for previews (a 65-point cube takes a while to read).
    cache: HashMap<String, Arc<Vec<Layer>>>,
}

/// The library folder: next to the presets folder.
pub fn dir() -> PathBuf {
    crate::presets::dir().parent().map(|p| p.join("library")).unwrap_or_else(|| PathBuf::from("library"))
}

impl Library {
    pub fn open(root: &Path) -> Library {
        let meta = std::fs::read_to_string(root.join(META)).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
        let mut lib = Library { root: root.to_path_buf(), packs: Vec::new(), items: Vec::new(), meta, cache: HashMap::new() };
        lib.rescan();
        lib
    }

    /// Read the folders again (after changes on disk).
    pub fn rescan(&mut self) {
        self.packs.clear();
        self.items.clear();
        self.cache.clear();
        let Ok(rd) = std::fs::read_dir(&self.root) else { return };
        let mut packs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
        packs.sort();
        for p in packs {
            let pack = p.file_name().unwrap_or_default().to_string_lossy().into_owned();
            let mut files = Vec::new();
            walk(&p, &mut files);
            files.sort();
            for f in files {
                let Some(kind) = ItemKind::of(&f) else { continue };
                let rel = f.strip_prefix(&self.root).unwrap_or(&f);
                let id = rel.components().map(|c| c.as_os_str().to_string_lossy()).collect::<Vec<_>>().join("/");
                let name = f.file_stem().unwrap_or_default().to_string_lossy().into_owned();
                self.items.push(Item { id, pack: pack.clone(), name, kind, path: f });
            }
            self.packs.push(pack);
        }
        // Forget metadata for items that are gone.
        let ids: BTreeSet<&str> = self.items.iter().map(|i| i.id.as_str()).collect();
        self.meta.favourites.retain(|f| ids.contains(f.as_str()));
        self.meta.lut_space.retain(|f, _| ids.contains(f.as_str()));
    }

    fn save_meta(&self) -> std::io::Result<()> {
        std::fs::create_dir_all(&self.root)?;
        let json = serde_json::to_string_pretty(&self.meta).map_err(std::io::Error::other)?;
        let tmp = self.root.join(format!("{META}.tmp"));
        std::fs::write(&tmp, json)?;
        std::fs::rename(tmp, self.root.join(META))
    }

    /// Items whose name or pack contains `query` (any case), optionally
    /// only favourites or one pack.
    pub fn search(&self, query: &str, pack: Option<&str>, favourites_only: bool) -> Vec<&Item> {
        let q = query.trim().to_lowercase();
        self.items
            .iter()
            .filter(|i| pack.is_none_or(|p| i.pack == p))
            .filter(|i| !favourites_only || self.is_favourite(&i.id))
            .filter(|i| q.is_empty() || i.name.to_lowercase().contains(&q) || i.pack.to_lowercase().contains(&q))
            .collect()
    }

    pub fn is_favourite(&self, id: &str) -> bool {
        self.meta.favourites.contains(id)
    }

    pub fn set_favourite(&mut self, id: &str, on: bool) -> std::io::Result<()> {
        if on {
            self.meta.favourites.insert(id.to_string());
        } else {
            self.meta.favourites.remove(id);
        }
        self.save_meta()
    }

    /// The space a LUT expects (Rec.709 unless set: what most look LUTs are).
    pub fn lut_space(&self, id: &str) -> LutSpace {
        self.meta.lut_space.get(id).copied().unwrap_or(LutSpace::Rec709)
    }

    pub fn set_lut_space(&mut self, id: &str, space: LutSpace) -> std::io::Result<()> {
        self.meta.lut_space.insert(id.to_string(), space);
        self.cache.remove(id);
        self.save_meta()
    }

    /// The item's layers: a LUT as one layer, a look as its own layers.
    /// Layer ids are 0; give them fresh ones before adding to a grade.
    pub fn layers(&mut self, id: &str) -> Result<Arc<Vec<Layer>>, String> {
        if let Some(l) = self.cache.get(id) {
            return Ok(l.clone());
        }
        let item = self.items.iter().find(|i| i.id == id).ok_or_else(|| format!("{id} is not in the library"))?;
        let layers = match item.kind {
            ItemKind::Lut => {
                let text = std::fs::read_to_string(&item.path).map_err(|e| e.to_string())?;
                let lut = Lut::parse_cube(&text).map_err(|e| format!("{}: {e}", item.name))?;
                let op = Operation::Lut(LutOp { source: format!("library:{id}"), space: self.lut_space(id), lut: Arc::new(lut) });
                vec![Layer { name: item.name.clone(), operations: vec![op], ..Default::default() }]
            }
            ItemKind::Look => Preset::load(&item.path).map_err(|e| format!("{}: {e}", item.name))?.layers,
        };
        let layers = Arc::new(layers);
        self.cache.insert(id.to_string(), layers.clone());
        Ok(layers)
    }

    /// Copy a folder, a .zip, or one .cube/.facetlook file into a pack
    /// (named after the source, made unique). Only LUTs and looks are
    /// copied. Returns the pack name and how many items came in.
    pub fn import(&mut self, src: &Path) -> Result<(String, usize), String> {
        let stem = src.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        let is_zip = src.extension().is_some_and(|e| e.eq_ignore_ascii_case("zip"));
        let single = ItemKind::of(src).is_some();
        let pack = self.unique_pack(if single { "Imported" } else { &stem }, single);
        let dest = self.root.join(&pack);
        let n = if src.is_dir() {
            let mut files = Vec::new();
            walk(src, &mut files);
            let mut n = 0;
            for f in files.iter().filter(|f| ItemKind::of(f).is_some()) {
                let rel = f.strip_prefix(src).map_err(|e| e.to_string())?;
                let to = dest.join(rel);
                std::fs::create_dir_all(to.parent().unwrap_or(&dest)).map_err(|e| e.to_string())?;
                std::fs::copy(f, &to).map_err(|e| e.to_string())?;
                n += 1;
            }
            n
        } else if is_zip {
            unzip(src, &dest)?
        } else if single {
            std::fs::create_dir_all(&dest).map_err(|e| e.to_string())?;
            let name = src.file_name().unwrap_or_default();
            let mut to = dest.join(name);
            let mut k = 2;
            while to.exists() {
                to = dest.join(format!("{stem} {k}.{}", src.extension().unwrap_or_default().to_string_lossy()));
                k += 1;
            }
            std::fs::copy(src, &to).map_err(|e| e.to_string())?;
            1
        } else {
            return Err(format!("{} is not a folder, a .zip, a .cube LUT or a look", src.display()));
        };
        if n == 0 && !single {
            std::fs::remove_dir_all(&dest).ok();
            return Err(format!("No LUTs or looks in {}", src.display()));
        }
        self.rescan();
        Ok((pack, n))
    }

    /// A pack name not yet used. Loose files share one pack.
    fn unique_pack(&self, base: &str, shared: bool) -> String {
        let base = crate::naming::sanitize(base.trim());
        let base = if base.is_empty() { "Pack".to_string() } else { base };
        if shared || !self.root.join(&base).exists() {
            return base;
        }
        (2..).map(|k| format!("{base} {k}")).find(|n| !self.root.join(n).exists()).unwrap()
    }

    pub fn rename_pack(&mut self, from: &str, to: &str) -> Result<(), String> {
        let to = crate::naming::sanitize(to.trim());
        if to.is_empty() || to == from {
            return Ok(());
        }
        if self.root.join(&to).exists() {
            return Err(format!("There is already a pack called {to}"));
        }
        std::fs::rename(self.root.join(from), self.root.join(&to)).map_err(|e| e.to_string())?;
        let prefix = format!("{from}/");
        let moved = |id: &String| id.strip_prefix(&prefix).map(|rest| format!("{to}/{rest}"));
        self.meta.favourites = self.meta.favourites.iter().map(|f| moved(f).unwrap_or_else(|| f.clone())).collect();
        self.meta.lut_space = self.meta.lut_space.iter().map(|(f, s)| (moved(f).unwrap_or_else(|| f.clone()), *s)).collect();
        self.save_meta().map_err(|e| e.to_string())?;
        self.rescan();
        Ok(())
    }

    pub fn delete_pack(&mut self, pack: &str) -> Result<(), String> {
        if pack.is_empty() || pack.contains(['/', '\\']) || pack == "." || pack == ".." {
            return Err(format!("{pack} is not a pack"));
        }
        std::fs::remove_dir_all(self.root.join(pack)).map_err(|e| e.to_string())?;
        self.rescan();
        self.save_meta().map_err(|e| e.to_string())
    }

    pub fn delete_item(&mut self, id: &str) -> Result<(), String> {
        let item = self.items.iter().find(|i| i.id == id).ok_or_else(|| format!("{id} is not in the library"))?;
        std::fs::remove_file(&item.path).map_err(|e| e.to_string())?;
        self.rescan();
        self.save_meta().map_err(|e| e.to_string())
    }
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        let hidden = p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with('.') || n == "__MACOSX");
        if hidden {
            continue;
        }
        if p.is_dir() {
            walk(&p, out);
        } else {
            out.push(p);
        }
    }
}

/// Extract the LUTs and looks of a zip into `dest`. Entries that would land
/// outside `dest` are skipped, as are hidden files and anything over 64 MB.
fn unzip(src: &Path, dest: &Path) -> Result<usize, String> {
    const MAX: u64 = 64 << 20;
    let file = std::fs::File::open(src).map_err(|e| e.to_string())?;
    let mut zip = zip::ZipArchive::new(file).map_err(|e| format!("{}: {e}", src.display()))?;
    let mut n = 0;
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i).map_err(|e| e.to_string())?;
        let Some(rel) = entry.enclosed_name() else { continue };
        let safe = rel.components().all(|c| matches!(c, Component::Normal(s) if !s.to_string_lossy().starts_with('.') && s != "__MACOSX"));
        if !entry.is_file() || !safe || ItemKind::of(&rel).is_none() || entry.size() > MAX {
            continue;
        }
        let to = dest.join(&rel);
        std::fs::create_dir_all(to.parent().unwrap_or(dest)).map_err(|e| e.to_string())?;
        let mut bytes = Vec::new();
        (&mut entry).take(MAX).read_to_end(&mut bytes).map_err(|e| e.to_string())?;
        std::fs::write(&to, bytes).map_err(|e| e.to_string())?;
        n += 1;
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("facet_library_{}_{name}", std::process::id()));
        std::fs::remove_dir_all(&d).ok();
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn warm_cube() -> String {
        Lut::bake_3d(5, "warm", |c| [c[0] * 1.1, c[1], c[2] * 0.9]).to_cube()
    }

    fn look() -> String {
        let p = Preset { name: "Lift".into(), layers: vec![Layer { name: "Lift".into(), ..Default::default() }, Layer { name: "Two".into(), ..Default::default() }] };
        serde_json::to_string(&p).unwrap()
    }

    #[test]
    fn folders_zips_and_files_import_and_organise() {
        let src = scratch("src");
        std::fs::create_dir_all(src.join("Film/Sub")).unwrap();
        std::fs::write(src.join("Film/Warm.cube"), warm_cube()).unwrap();
        std::fs::write(src.join("Film/Sub/Cool.CUBE"), warm_cube()).unwrap();
        std::fs::write(src.join("Film/Lift.facetlook"), look()).unwrap();
        std::fs::write(src.join("Film/readme.txt"), "not a LUT").unwrap();
        std::fs::write(src.join("Film/.hidden.cube"), "junk").unwrap();

        let root = scratch("lib");
        let mut lib = Library::open(&root);
        assert!(lib.items.is_empty());
        assert_eq!(lib.import(&src.join("Film")).unwrap(), ("Film".to_string(), 3));
        // A second import of the same folder gets its own pack.
        assert_eq!(lib.import(&src.join("Film")).unwrap(), ("Film 2".to_string(), 3));
        assert_eq!(lib.packs, ["Film", "Film 2"]);
        let ids: Vec<&str> = lib.search("", Some("Film"), false).iter().map(|i| i.id.as_str()).collect();
        assert_eq!(ids, ["Film/Lift.facetlook", "Film/Sub/Cool.CUBE", "Film/Warm.cube"]);

        // A zip: only LUTs and looks, nothing outside the pack.
        let zip_path = src.join("Pack.zip");
        let mut w = zip::ZipWriter::new(std::fs::File::create(&zip_path).unwrap());
        let opts = zip::write::SimpleFileOptions::default();
        for (name, body) in [("LUTs/Teal.cube", warm_cube()), ("__MACOSX/LUTs/._Teal.cube", "junk".into()), ("../evil.cube", warm_cube()), ("notes.txt", "x".into())] {
            w.start_file(name, opts).unwrap();
            w.write_all(body.as_bytes()).unwrap();
        }
        w.finish().unwrap();
        assert_eq!(lib.import(&zip_path).unwrap(), ("Pack".to_string(), 1));
        assert!(root.join("Pack/LUTs/Teal.cube").exists() && !root.join("evil.cube").exists() && !src.join("evil.cube").exists());

        // Loose files share an "Imported" pack.
        assert_eq!(lib.import(&src.join("Film/Warm.cube")).unwrap(), ("Imported".to_string(), 1));
        assert_eq!(lib.import(&src.join("Film/Warm.cube")).unwrap(), ("Imported".to_string(), 1));
        assert_eq!(lib.search("warm", Some("Imported"), false).len(), 2);
        assert!(lib.import(&src.join("Film/readme.txt")).is_err());

        // Search, favourites and spaces survive reopening and renaming.
        assert_eq!(lib.search("TEAL", None, false).len(), 1);
        lib.set_favourite("Film/Warm.cube", true).unwrap();
        lib.set_lut_space("Film/Warm.cube", LutSpace::Working).unwrap();
        let mut lib = Library::open(&root);
        assert_eq!(lib.search("", None, true).len(), 1);
        lib.rename_pack("Film", "Film Looks").unwrap();
        assert!(lib.is_favourite("Film Looks/Warm.cube") && !lib.is_favourite("Film/Warm.cube"));
        assert_eq!(lib.lut_space("Film Looks/Warm.cube"), LutSpace::Working);
        assert_eq!(lib.lut_space("Film Looks/Sub/Cool.CUBE"), LutSpace::Rec709);
        assert!(lib.rename_pack("Film Looks", "Film 2").is_err());

        // Items become layers.
        let lut = lib.layers("Film Looks/Warm.cube").unwrap();
        assert_eq!(lut.len(), 1);
        assert!(matches!(&lut[0].operations[0], Operation::Lut(op) if op.space == LutSpace::Working && op.lut.size == 5));
        let look = lib.layers("Film Looks/Lift.facetlook").unwrap();
        assert_eq!(look.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(), ["Lift", "Two"]);
        assert!(lib.layers("nope").is_err());

        // Deleting.
        lib.delete_item("Film Looks/Warm.cube").unwrap();
        assert!(!lib.is_favourite("Film Looks/Warm.cube"));
        lib.delete_pack("Film 2").unwrap();
        assert!(lib.delete_pack("..").is_err());
        assert_eq!(lib.packs, ["Film Looks", "Imported", "Pack"]);
        std::fs::remove_dir_all(src).ok();
        std::fs::remove_dir_all(root).ok();
    }
}
