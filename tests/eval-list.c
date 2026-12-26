/* Evaluators in display lists. See eval-list.md for build commands. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#ifdef __EMSCRIPTEN__
#include <GL/gl.h>
#include <gl4esinit.h>
#include <emscripten/html5.h>
#elif defined(__APPLE__)
#include <GLUT/glut.h>
#else
#include <GL/glut.h>
#endif

#define CELL 32
#define COLUMNS 12

static int cells, failures;

/* Bilinear patches in the plane z = 0, counterclockwise from the front. */
#define PATCH(x0, x1) {x0, -.75f, 0, x1, -.75f, 0, x0, .75f, 0, x1, .75f, 0}
static const GLfloat square[12] = PATCH(-.75f, .75f), offscreen[12] = PATCH(2, 3),
                     left[12] = PATCH(-.75f, -.25f), right[12] = PATCH(.25f, .75f);

static void map(const GLfloat *net)
{
    glMap2f(GL_MAP2_VERTEX_3, 0, 1, 3, 2, 0, 1, 6, 2, net);
}

static void mesh(void)
{
    glEvalMesh2(GL_FILL, 0, 4, 0, 4);
}

/* A mesh that enables its map itself. */
static void patch(void)
{
    glEnable(GL_MAP2_VERTEX_3);
    mesh();
    glDisable(GL_MAP2_VERTEX_3);
}

static void quad(float x0, float x1)
{
    glBegin(GL_QUADS);
    glVertex2f(x0, -.5f);
    glVertex2f(x1, -.5f);
    glVertex2f(x1, .5f);
    glVertex2f(x0, .5f);
    glEnd();
}

/* Each case draws in its own cell, starting with an orange color, the square
 * as the map, a 4 x 4 grid and the map disabled. */
static void begin(void)
{
    glViewport(cells % COLUMNS * CELL, cells / COLUMNS * CELL, CELL, CELL);
    cells++;
    glDisable(GL_MAP2_VERTEX_3);
    glColor3f(1, .6f, .2f);
    glNormal3f(0, 0, 1);
    map(square);
    glMapGrid2f(4, 0, 1, 4, 0, 1);
}

/* The color at x, y (-1 to 1) of the current cell. */
static void expect(const char *name, float x, float y, int r, int g, int b)
{
    GLint v[4];
    GLubyte p[4];
    glGetIntegerv(GL_VIEWPORT, v);
    glReadPixels(v[0] + (int)((x + 1) * CELL / 2), v[1] + (int)((y + 1) * CELL / 2),
                 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, p);
    int ok = abs(p[0] - r) <= 2 && abs(p[1] - g) <= 2 && abs(p[2] - b) <= 2;
    GLenum error = glGetError();
    printf("%s %-46s %3d %3d %3d", ok && !error ? "  ok" : "FAIL", name, p[0], p[1], p[2]);
    if (!ok)
        printf("  expected %d %d %d", r, g, b);
    if (error)
        printf("  GL error 0x%x", error);
    printf("\n");
    failures += !ok || error;
}
#define ORANGE 255, 153, 51
#define BLACK 0, 0, 0

static int check(void)
{
    GLuint list = glGenLists(2);
    GLfloat net[12];
    cells = failures = 0;
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    begin();
    patch();
    expect("drawn directly", 0, 0, ORANGE);

    /* The mesh reads its enables, maps and grid when the list is called. */
    begin();
    glNewList(list, GL_COMPILE);
    patch();
    glEndList();
    glCallList(list);
    expect("enabled in the list", 0, 0, ORANGE);

    begin();
    glEnable(GL_MAP2_VERTEX_3);
    glNewList(list, GL_COMPILE);
    patch();
    glEndList();
    glDisable(GL_MAP2_VERTEX_3);
    glCallList(list);
    expect("enabled in the list and before it", 0, 0, ORANGE);

    begin();
    glEnable(GL_MAP2_VERTEX_3);
    glNewList(list, GL_COMPILE);
    mesh();
    glEndList();
    glDisable(GL_MAP2_VERTEX_3);
    glCallList(list);
    expect("only enabled while compiling", 0, 0, BLACK);

    begin();
    glNewList(list, GL_COMPILE);
    mesh();
    glEndList();
    glEnable(GL_MAP2_VERTEX_3);
    map(left);
    glCallList(list);
    map(right);
    glCallList(list);
    expect("the caller's maps: left", -.5f, 0, ORANGE);
    expect("the caller's maps: between", 0, 0, BLACK);
    expect("the caller's maps: right", .5f, 0, ORANGE);

    begin();
    glNewList(list, GL_COMPILE);
    glEnable(GL_MAP2_VERTEX_3);
    glEvalMesh2(GL_FILL, 0, 1, 0, 1);
    glEndList();
    glMapGrid2f(1, 0, .4f, 1, 0, 1);
    glCallList(list);
    glMapGrid2f(1, .6f, 1, 1, 0, 1);
    glCallList(list);
    expect("the caller's grids: left", -.5f, 0, ORANGE);
    expect("the caller's grids: between", 0, 0, BLACK);
    expect("the caller's grids: right", .5f, 0, ORANGE);

    /* Compiling a list doesn't change the current map or grid. */
    begin();
    glNewList(list, GL_COMPILE);
    map(offscreen);
    glEndList();
    patch();
    expect("a map compiled but not called", 0, 0, ORANGE);
    glCallList(list);
    glClear(GL_COLOR_BUFFER_BIT);
    patch();
    expect("a map compiled and called", 0, 0, BLACK);

    begin();
    glNewList(list, GL_COMPILE);
    glMapGrid2f(4, 2, 3, 4, 0, 1);
    glEndList();
    patch();
    expect("a grid compiled but not called", 0, 0, ORANGE);
    glCallList(list);
    glClear(GL_COLOR_BUFFER_BIT);
    patch();
    expect("a grid compiled and called", 0, 0, BLACK);

    /* Every mesh gets the map and grid defined before it in the list. */
    for (int i = 0; i < 6; i++)
        net[2 * i] = left[2 * i], net[2 * i + 1] = left[2 * i + 1];
    begin();
    glEnable(GL_MAP2_VERTEX_3);
    glNewList(list, GL_COMPILE);
    glEnable(GL_MAP2_VERTEX_3);
    map(net);
    mesh();
    glMap2d(GL_MAP2_VERTEX_3, 0, 1, 6, 2, 0, 1, 3, 2,
            (GLdouble[]){.25, -.75, 0, .25, .75, 0, .75, -.75, 0, .75, .75, 0});
    glMapGrid2d(2, 0, 1, 2, 0, 1);
    glEvalMesh2(GL_FILL, 0, 2, 0, 2);
    glDisable(GL_MAP2_VERTEX_3);
    glEndList();
    for (int i = 0; i < 12; i++)
        net[i] = 9; /* the list has its own copy */
    glCallList(list);
    expect("two patches in a list: left", -.5f, 0, ORANGE);
    expect("two patches in a list: between", 0, 0, BLACK);
    expect("two patches in a list: right", .5f, 0, ORANGE);

    /* A map stays after the list that defined it, and the other way round. */
    begin();
    glNewList(list, GL_COMPILE);
    map(left);
    patch();
    glEndList();
    glCallList(list);
    map(right);
    glCallList(list);
    expect("a list keeps its map: left", -.5f, 0, ORANGE);
    expect("a list keeps its map: right", .5f, 0, BLACK);
    glNewList(list, GL_COMPILE);
    glEndList();
    glClear(GL_COLOR_BUFFER_BIT);
    patch();
    expect("a map outlives its list", -.5f, 0, ORANGE);

    begin();
    map(offscreen);
    glNewList(list, GL_COMPILE_AND_EXECUTE);
    map(left);
    patch();
    glEndList();
    expect("GL_COMPILE_AND_EXECUTE", -.5f, 0, ORANGE);
    glClear(GL_COLOR_BUFFER_BIT);
    patch();
    expect("GL_COMPILE_AND_EXECUTE sets the map", -.5f, 0, ORANGE);

    begin();
    glNewList(list, GL_COMPILE);
    map(left);
    patch();
    glEndList();
    glNewList(list + 1, GL_COMPILE);
    glCallList(list);
    map(right);
    patch();
    glEndList();
    glNewList(list, GL_COMPILE);
    glEndList();
    glEnable(GL_MAP2_VERTEX_3);
    glNewList(list, GL_COMPILE);
    map(left);
    patch();
    glEndList();
    glCallList(list + 1);
    expect("a list in a list: left", -.5f, 0, ORANGE);
    expect("a list in a list: right", .5f, 0, ORANGE);

    /* Order: a mesh among other commands, and lists among direct drawing. */
    begin();
    glNewList(list, GL_COMPILE);
    glColor3f(1, 0, 0);
    quad(-1, 1);
    glColor3f(0, 1, 0);
    patch();
    glPushMatrix();
    glTranslatef(1, 0, 0);
    glColor3f(0, 0, 1);
    quad(-1, 0);
    glPopMatrix();
    glEndList();
    glCallList(list);
    expect("quad, mesh, quad: left", -.9f, 0, 255, 0, 0);
    expect("quad, mesh, quad: middle", -.4f, 0, 0, 255, 0);
    expect("quad, mesh, quad: right", .4f, 0, 0, 0, 255);

    begin();
    glNewList(list, GL_COMPILE);
    mesh();
    glEndList();
    glColor3f(1, 0, 0);
    quad(-1, 1);
    glEnable(GL_MAP2_VERTEX_3);
    map(left);
    glColor3f(0, 1, 0);
    glCallList(list);
    map(right);
    glCallList(list);
    glDisable(GL_MAP2_VERTEX_3);
    glCallList(list);
    glColor3f(0, 0, 1);
    quad(.5f, 1);
    expect("called between quads: left", -.5f, 0, 0, 255, 0);
    expect("called between quads: middle", 0, 0, 255, 0, 0);
    expect("called between quads: map on the right", .4f, 0, 0, 255, 0);
    expect("called between quads: right", .8f, 0, 0, 0, 255);

    /* Evaluated colors and normals aren't the current color and normal. */
    begin();
    glNewList(list, GL_COMPILE);
    glMap2f(GL_MAP2_COLOR_4, 0, 1, 4, 2, 0, 1, 8, 2,
            (GLfloat[]){0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1});
    glEnable(GL_MAP2_COLOR_4);
    map(left);
    patch();
    glDisable(GL_MAP2_COLOR_4);
    quad(.25f, .75f);
    glEndList();
    glCallList(list);
    expect("GL_MAP2_COLOR_4", -.5f, 0, 0, 255, 0);
    expect("the color after GL_MAP2_COLOR_4", .5f, 0, ORANGE);

    begin();
    glLightfv(GL_LIGHT0, GL_POSITION, (GLfloat[]){0, 0, 1, 0});
    glEnable(GL_LIGHT0);
    glLightModelfv(GL_LIGHT_MODEL_AMBIENT, (GLfloat[]){0, 0, 0, 1});
    glNewList(list, GL_COMPILE);
    glMaterialfv(GL_FRONT, GL_DIFFUSE, (GLfloat[]){1, .6f, .2f, 1});
    glEnable(GL_LIGHTING);
    glEnable(GL_AUTO_NORMAL);
    map((GLfloat[]){-.75f, -.75f, .4f, -.25f, -.75f, -.4f, -.75f, .75f, .4f, -.25f, .75f, -.4f});
    patch();
    glDisable(GL_AUTO_NORMAL);
    quad(.25f, .75f);
    glDisable(GL_LIGHTING);
    glEndList();
    glCallList(list);
    expect("GL_AUTO_NORMAL", -.5f, 0, 135, 81, 27);
    expect("the normal after GL_AUTO_NORMAL", .5f, 0, ORANGE);

    /* glEvalCoord2 in a list, with the list's own map. gl4es evaluates these
     * while compiling, so the map has to be enabled then. */
    begin();
    map(offscreen);
    glEnable(GL_MAP2_VERTEX_3);
    glNewList(list, GL_COMPILE);
    map(square);
    glMapGrid2f(1, 0, 1, 1, 0, 1);
    glBegin(GL_QUADS);
    glEvalCoord2f(0, 0);
    glEvalCoord2f(1, 0);
    glEvalPoint2(1, 1);
    glEvalPoint2(0, 1);
    glEnd();
    glEndList();
    glCallList(list);
    expect("glEvalCoord2, glEvalPoint2", 0, 0, ORANGE);
    glDisable(GL_MAP2_VERTEX_3);

    glDeleteLists(list, 2);
    printf("%d failed\n", failures);
    return failures != 0;
}

#ifdef __EMSCRIPTEN__
int main(void)
{
    EmscriptenWebGLContextAttributes attrs;
    emscripten_webgl_init_context_attributes(&attrs);
    attrs.majorVersion = 2;
    emscripten_set_canvas_element_size("#canvas", COLUMNS * CELL, 128);
    EMSCRIPTEN_WEBGL_CONTEXT_HANDLE ctx = emscripten_webgl_create_context("#canvas", &attrs);
    if (ctx <= 0 || emscripten_webgl_make_context_current(ctx) != EMSCRIPTEN_RESULT_SUCCESS)
        return 2;
    initialize_gl4es();
    return check();
}
#else
static void display(void)
{
    exit(check());
}

int main(int argc, char **argv)
{
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_SINGLE | GLUT_RGB);
    glutInitWindowSize(COLUMNS * CELL, 128);
    glutCreateWindow("Evaluators in display lists");
    glutDisplayFunc(display);
    glutMainLoop();
    return 2;
}
#endif
