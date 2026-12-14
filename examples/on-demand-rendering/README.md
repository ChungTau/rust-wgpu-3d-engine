# on-demand-rendering

A static scene in `RenderMode::OnDemand`. The runner ticks the engine at
60 Hz and the example prints the engine's submission counter and the frame
scheduler's statistics once per second, showing that an idle scene submits
no GPU work:

```
[on-demand-rendering] t=  3.0s mode=OnDemand submissions=1 (+0) rendered=+0 idle_ticks=+60 paused_ticks=+0 dropped=+0
```

| Input | Action |
|---|---|
| `R` | rotate the torus by 15° (one frame) |
| `C` | recolour the sphere (one frame) |
| mouse drag / scroll | orbit, pan, zoom (frames only while moving) |
| `Space` | toggle continuous / on-demand (continuous spins the torus) |
| `P` | pause / resume |

Scripted check, in a real window:

```sh
cargo run -p engine-examples --bin on-demand-rendering -- --frames 120 --idle-check
```

After the first frame, 120 idle ticks must cause 0 submissions, one mutation
exactly 1, and 120 further idle ticks again 0; the binary exits non-zero
otherwise. The regression tests run the same check headlessly.

![on-demand rendering](../../docs/images/on-demand.png)
