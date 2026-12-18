//! Minimal protobuf surgery on ONNX models: set a model's fixed image input
//! size. Fully convolutional models (U2-Net) run at any size, but some are
//! exported with the size fixed; smaller inputs cost less, and ONNX Runtime
//! plans best for fixed sizes. Everything but the path to the input's shape
//! is copied byte for byte.

fn varint(b: &[u8], i: &mut usize) -> Option<u64> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let byte = *b.get(*i)?;
        *i += 1;
        v |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Some(v);
        }
    }
    None
}

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

enum Edit {
    Keep,
    Drop,
    Replace(Vec<u8>),
}

/// Copy a message, letting `f` drop or rewrite its length-delimited fields.
fn rewrite(msg: &[u8], mut f: impl FnMut(u64, &[u8]) -> Option<Edit>) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(msg.len());
    let mut i = 0;
    while i < msg.len() {
        let start = i;
        let key = varint(msg, &mut i)?;
        let (field, wire) = (key >> 3, key & 7);
        match wire {
            0 => {
                varint(msg, &mut i)?;
            }
            1 => i += 8,
            5 => i += 4,
            2 => {
                let len = varint(msg, &mut i)? as usize;
                let body = msg.get(i..i.checked_add(len)?)?;
                i += len;
                match f(field, body)? {
                    Edit::Keep => {}
                    Edit::Drop => continue,
                    Edit::Replace(new) => {
                        put_varint(&mut out, key);
                        put_varint(&mut out, new.len() as u64);
                        out.extend_from_slice(&new);
                        continue;
                    }
                }
            }
            _ => return None,
        }
        out.extend_from_slice(msg.get(start..i)?);
    }
    Some(out)
}

/// ModelProto.graph = 7; GraphProto.input = 11, output = 12, value_info = 13,
/// initializer = 5; ValueInfoProto.name = 1, type = 2; TypeProto.tensor_type
/// = 1; TypeProto.Tensor.shape = 2; TensorShapeProto.dim = 1;
/// Dimension.dim_value = 1.
///
/// Sets the last two dimensions of the first graph input that is not an
/// initializer to `height` x `width`, and drops the output shapes and the
/// value_info hints, which ONNX Runtime infers again. None if the model
/// cannot be parsed or has no 4-D input.
pub fn set_input_size(model: &[u8], height: u32, width: u32) -> Option<Vec<u8>> {
    let mut done = false;
    let out = rewrite(model, |field, graph| {
        if field != 7 {
            return Some(Edit::Keep);
        }
        let initializers = names(graph, 5);
        Some(Edit::Replace(rewrite(graph, |field, body| match field {
            11 if !done && !initializers.contains(&name(body)) => {
                let new = set_dims(body, height, width)?;
                done = true;
                Some(Edit::Replace(new))
            }
            12 => Some(Edit::Replace(rewrite(body, |f, _| Some(if f == 2 { Edit::Drop } else { Edit::Keep }))?)),
            13 => Some(Edit::Drop),
            _ => Some(Edit::Keep),
        })?))
    })?;
    done.then_some(out)
}

/// The `name` (field 1) of a ValueInfoProto or TensorProto (field 8).
fn name(msg: &[u8]) -> String {
    let mut n = String::new();
    rewrite(msg, |f, b| {
        if f == 1 && n.is_empty() {
            n = String::from_utf8_lossy(b).into_owned();
        }
        Some(Edit::Keep)
    });
    n
}

fn names(graph: &[u8], field: u64) -> Vec<String> {
    let mut v = Vec::new();
    rewrite(graph, |f, b| {
        if f == field {
            // TensorProto.name is field 8.
            let mut n = String::new();
            rewrite(b, |g, s| {
                if g == 8 {
                    n = String::from_utf8_lossy(s).into_owned();
                }
                Some(Edit::Keep)
            });
            v.push(n);
        }
        Some(Edit::Keep)
    });
    v
}

fn set_dims(value_info: &[u8], height: u32, width: u32) -> Option<Vec<u8>> {
    let mut ok = false;
    let out = rewrite(value_info, |f, ty| {
        if f != 2 {
            return Some(Edit::Keep);
        }
        Some(Edit::Replace(rewrite(ty, |f, tensor| {
            if f != 1 {
                return Some(Edit::Keep);
            }
            Some(Edit::Replace(rewrite(tensor, |f, shape| {
                if f != 2 {
                    return Some(Edit::Keep);
                }
                let count = {
                    let mut n = 0;
                    rewrite(shape, |f, _| {
                        n += usize::from(f == 1);
                        Some(Edit::Keep)
                    })?;
                    n
                };
                if count != 4 {
                    return None;
                }
                let mut k = 0;
                ok = true;
                Some(Edit::Replace(rewrite(shape, |f, _| {
                    if f != 1 {
                        return Some(Edit::Keep);
                    }
                    k += 1;
                    let v = match k {
                        3 => height,
                        4 => width,
                        _ => return Some(Edit::Keep),
                    };
                    let mut dim = vec![0x08];
                    put_varint(&mut dim, u64::from(v));
                    Some(Edit::Replace(dim))
                })?))
            })?))
        })?))
    })?;
    ok.then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn varints_round_trip() {
        for v in [0u64, 1, 127, 128, 300, 1 << 35] {
            let mut b = Vec::new();
            put_varint(&mut b, v);
            assert_eq!(varint(&b, &mut 0), Some(v));
        }
    }

    #[test]
    fn rejects_garbage() {
        assert!(set_input_size(&[0xff, 0xff, 0xff], 8, 8).is_none());
        assert!(set_input_size(&[], 8, 8).is_none());
    }
}
