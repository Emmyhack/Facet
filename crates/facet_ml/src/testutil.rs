//! A tiny ONNX model written by hand, for tests and benchmarks without a
//! real model: out = sigmoid(w . rgb + b), a 1x1 convolution. With the
//! default weights it selects red things (red minus blue).

/// Protobuf writer: just the field types ONNX needs.
struct Pb(Vec<u8>);

impl Pb {
    fn varint(&mut self, mut v: u64) {
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                self.0.push(b);
                break;
            }
            self.0.push(b | 0x80);
        }
    }
    fn key(&mut self, field: u32, wire: u32) {
        self.varint(((field << 3) | wire) as u64);
    }
    fn int(&mut self, field: u32, v: i64) {
        self.key(field, 0);
        self.varint(v as u64);
    }
    fn bytes(&mut self, field: u32, b: &[u8]) {
        self.key(field, 2);
        self.varint(b.len() as u64);
        self.0.extend_from_slice(b);
    }
    fn msg(&mut self, field: u32, f: impl FnOnce(&mut Pb)) {
        let mut inner = Pb(Vec::new());
        f(&mut inner);
        self.bytes(field, &inner.0);
    }
}

fn tensor(pb: &mut Pb, name: &str, dims: &[i64], data: &[f32]) {
    for d in dims {
        pb.int(1, *d);
    }
    pb.int(2, 1); // FLOAT
    pb.bytes(8, name.as_bytes());
    let raw: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    pb.bytes(9, &raw);
}

fn value_info(pb: &mut Pb, name: &str, dims: &[i64]) {
    pb.bytes(1, name.as_bytes());
    pb.msg(2, |t| {
        t.msg(1, |tt| {
            tt.int(1, 1);
            tt.msg(2, |shape| {
                for d in dims {
                    shape.msg(1, |dim| dim.int(1, *d));
                }
            });
        });
    });
}

/// An ONNX model taking [1, 3, size, size] and giving [1, 1, size, size].
pub fn conv_sigmoid_model(size: i64, weights: [f32; 3], bias: f32) -> Vec<u8> {
    let mut m = Pb(Vec::new());
    m.int(1, 8); // ir_version
    m.bytes(2, b"facet test");
    m.msg(7, |g| {
        g.msg(1, |n| {
            for i in ["image", "w", "b"] {
                n.bytes(1, i.as_bytes());
            }
            n.bytes(2, b"z");
            n.bytes(4, b"Conv");
        });
        g.msg(1, |n| {
            n.bytes(1, b"z");
            n.bytes(2, b"mask");
            n.bytes(4, b"Sigmoid");
        });
        g.bytes(2, b"test");
        g.msg(5, |t| tensor(t, "w", &[1, 3, 1, 1], &weights));
        g.msg(5, |t| tensor(t, "b", &[1], &[bias]));
        g.msg(11, |v| value_info(v, "image", &[1, 3, size, size]));
        g.msg(12, |v| value_info(v, "mask", &[1, 1, size, size]));
    });
    m.msg(8, |o| {
        o.bytes(1, b"");
        o.int(2, 13);
    });
    m.0
}

/// Write the test model and a manifest for it into `dir` as `<kind>.json`.
pub fn install_test_model(dir: &std::path::Path, kind: &str, size: u32, weights: [f32; 3], bias: f32) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join(format!("{kind}.onnx")), conv_sigmoid_model(size as i64, weights, bias))?;
    std::fs::write(
        dir.join(format!("{kind}.json")),
        format!(r#"{{"model": "{kind}.onnx", "name": "test {kind}", "license": "test", "width": {size}, "height": {size}}}"#),
    )
}
