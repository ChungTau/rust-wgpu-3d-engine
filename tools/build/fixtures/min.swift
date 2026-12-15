// The smallest Swift consumer of the C module, compiled by tools/build/link-matrix.sh with
// plain `swiftc` (default flags) against every slice of the final XCFramework, importing the
// module map the slice carries. It is never run: the link is the test.

import WGPU3DEngineFFI

var engine: W3DEngine = 0
let status = w3d_engine_create(nil, &engine)
print(status)
