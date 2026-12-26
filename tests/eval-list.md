# Evaluators in display lists

[eval-list.c](eval-list.c) calls `glMap2`, `glMapGrid2` and `glEvalMesh2`
from display lists and reads back a pixel for each of 36 checks. Each prints
`ok` or `FAIL` with the color it found, and the program returns 0 if all
passed, 1 if not and 2 if it can't create a WebGL context.

| | Failed checks |
| --- | ---: |
| c32ca4a9, WebGL 2 and Mesa GLES 2 | 18 |
| fixed, WebGL 2 and Mesa GLES 2 | 0 |
| Apple OpenGL 2.1 | 0 |
| Mesa 25.2.8 desktop OpenGL | 1 |

Mesa's own OpenGL fails "the normal after GL_AUTO_NORMAL": it leaves the
last evaluated normal as the current one.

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

Open [the test](http://127.0.0.1:18766/) and check the console.

## What went wrong

[glEnable](../src/gl/enable.c) was recorded in the list, but
[glEvalMesh2](../src/gl/eval.c) walked the grid at once, with the enables,
maps and grid current while the list was compiled. A list that enabled its
map itself lost its surfaces, because the enable hadn't taken effect yet. A
map enabled only while compiling was drawn even if it was disabled when the
list was called. `glMap2` and `glMapGrid2` weren't recorded either: they
changed the current map and grid while compiling, and calling the list
didn't set them.

## How it works now

All three are recorded in order in a stage of the render list,
`STAGE_EVAL`, and [listdraw.c](../src/gl/listdraw.c) runs them when the list
is called. Maps are reference counted, so a list, the lists that call it and
the current state can share one.

A list with evaluators isn't added to a pending glBegin/glEnd batch, because
the maps could change before the batch is drawn.

## Still missing

- `glEvalCoord2` and `glEvalPoint2` in a list are evaluated while it's
  compiled, with the list's own maps but the enables from outside it.
- The 1D evaluators, `glMap1`, `glMapGrid1` and `glEvalMesh1`, aren't
  recorded.
