/*
 * The smallest consumer of the C ABI, compiled as C and as C++ by tools/build/link-matrix.sh
 * and linked against every slice of the final XCFramework with default flags.
 *
 * It is never run: the link is the test. tools/build/link-matrix.sh links it together with a
 * generated file that takes the address of every function the header declares, so that every
 * exported function, and every archive member behind it, reaches the linker.
 */

#include "w3d_engine.h"

int main(void) {
    W3DEngine engine = 0;
    return (int)w3d_engine_create(0, &engine);
}
