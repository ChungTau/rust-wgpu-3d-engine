# offscreen-rendering

No window at all: `Engine::new_headless` renders a small scene (a sphere
ringed by 36 tinted cube instances — one instanced draw call — on a ground
plane) into an offscreen texture, reads it back and writes a PNG. Prints the
image size and the adapter; exits non-zero on failure.

```sh
cargo run -p engine-examples --bin offscreen-rendering                      # out/offscreen.png
cargo run -p engine-examples --bin offscreen-rendering -- --out my.png --size 1280x720
```

![offscreen rendering](../../docs/images/offscreen.png)
