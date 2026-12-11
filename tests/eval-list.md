# PR 16 · Missing evaluator surfaces in display lists

[eval-list.c](eval-list.c) draws the same bilinear patch three times. The
control net and grid are defined once outside the lists. Every draw starts
with the vertex map disabled. The two lists contain identical commands.

| Center red, left to right | Apple OpenGL 2.1 | gl4es c32ca4a9, WebGL 2 |
| --- | ---: | ---: |
| Draw directly | 255 | 255 |
| Enable inside the list | 255 | 0 |
| Also enable before compilation, then disable before playback | 255 | 255 |

Both runs reported `GL_NO_ERROR`. Three orange squares should be visible.
The middle one disappears on gl4es. This also accounts for the missing
boiler, wheel rims and cab roof in the toy train.

## Run from the repository root

For the macOS reference, use the system headers and frameworks.

```sh
cc -O2 -Wall -Wextra -DGL_SILENCE_DEPRECATION tests/eval-list.c \
  -framework OpenGL -framework GLUT -o /tmp/eval-list
/tmp/eval-list
```

For WebGL 2, activate Emscripten first. Build in a disposable copy because
the gl4es CMake build writes the archive into the source tree's lib directory.

```sh
tmp=$(mktemp -d)
git archive HEAD | tar -x -C "$tmp"
cd "$tmp"
emcmake cmake -S . -B build -DNOX11=ON -DNOEGL=ON -DSTATICLIB=ON
cmake --build build --parallel 4
mkdir web
emcc -O2 -Wall -Wextra -Iinclude tests/eval-list.c lib/libGL.a \
  -sUSE_WEBGL2=1 -sFULL_ES2=1 -o web/index.html
python3 -m http.server 18766 --bind 127.0.0.1 --directory web
```

Open [the test](http://127.0.0.1:18766/) and check the console. The program
returns 0 for three red-channel values of 255 with no GL error, 1 for a
mismatch and 2 if it cannot create or activate the WebGL context.

## Where the commands diverge

[glEnable](../src/gl/enable.c) records the enable via
[PUSH_IF_COMPILING](../src/gl/loader.h) and returns. In contrast,
[glEvalMesh2](../src/gl/eval.c) immediately walks the grid. Its calls to
`glEvalCoord2f` check the live map enable in `p_map`. If that flag is clear,
the compiler emits no vertices. By the time [draw_renderlist](../src/gl/listdraw.c)
replays the enable, the patch has been lost.

Three more checks on the same builds distinguish a playback fix from a
workaround that temporarily enables evaluators while compiling. Start each
with the visible patch and its original grid.

| Experiment | Native center red | gl4es |
| --- | ---: | ---: |
| Compile an offscreen map with X in [2,3]. Draw directly without calling the list. | 255 | 0 |
| Compile a grid with U in [2,3]. Draw directly without calling the list. | 255 | 0 |
| Compile only the mesh while enabled. Disable the map and replay. | 0 | 255 |

The first two show that `glMap2f` and `glMapGrid2f` currently change live
state during compilation. The last shows that a list can also draw unwanted
geometry when the caller disables the map.

## Proposed implementation order

1. **Defer mesh expansion.** In [eval.c](../src/gl/eval.c), record the
   `glEvalMesh2` mode and inclusive grid bounds when `list.compiling` is set.
   Check argument validity at recording time. Leave map availability, enables
   and grid lookup until playback, before entering the existing tessellator.
   A mesh-only list can be compiled before its caller supplies any map.
2. **Preserve ordering.** Give evaluator commands an ordered render-list
   stage in [list.h](../src/gl/list.h) and dispatch from
   [listdraw.c](../src/gl/listdraw.c). Keep it out of pure-geometry merges.
   Finish any pending begin/end batch before the next list command. Verify
   the mesh draws between the recorded enable and disable even when a
   matrix change or another draw immediately follows it.
3. **Record definitions.** Store grid parameters by value. For `glMap2f`
   and `glMap2d`, copy strided control points at compilation using the
   [existing packing routines](../src/gl/array.c). The list owns the
   saved values. Replay must install independent evaluator storage with
   scratch space so redefining a map or deleting a list cannot invalidate
   the other. Cover copying and cleanup in `append_calllist` and
   `free_renderlist` in [list.c](../src/gl/list.c).
4. **Exercise replay.** Require the six results above, then repeat with
   `GL_COMPILE_AND_EXECUTE` (already replayed once by
   [glEndList](../src/gl/gl4es.c)), a nested list, modified input storage
   and two calls with different caller grids. Compare the train's
   `GL_MAP2_VERTEX_4` plus normal map and its `GL_MAP2_VERTEX_3` plus
   `GL_AUTO_NORMAL` against immediate rendering with the pre-enable
   workaround removed. Keep the shadow fix independent.

Start with the 2D mesh path. Explicit `glEvalCoord*` and `glEvalPoint*`
inside a caller's open primitive require preserving their position among
ordinary vertices. Track those and the 1D path separately.
