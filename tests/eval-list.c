/* All three patches should be visible. See eval-list.md for build commands. */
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

static void patch(void)
{
    glEnable(GL_MAP2_VERTEX_3);
    glEvalMesh2(GL_FILL, 0, 4, 0, 4);
    glDisable(GL_MAP2_VERTEX_3);
}

static int check(void)
{
    const GLfloat net[2][2][3] = {
        {{-.75f, -.75f, 0}, {.75f, -.75f, 0}},
        {{-.75f,  .75f, 0}, {.75f,  .75f, 0}}
    };
    GLubyte pixel[4], red[3];
    GLuint list = glGenLists(2);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glColor3f(1, .6f, .1f);
    glMap2f(GL_MAP2_VERTEX_3, 0, 1, 3, 2, 0, 1, 6, 2, &net[0][0][0]);
    glMapGrid2f(4, 0, 1, 4, 0, 1);

    /* Identical lists, differing only in the enable at compile time. */
    glDisable(GL_MAP2_VERTEX_3);
    glNewList(list, GL_COMPILE);
    patch();
    glEndList();

    glEnable(GL_MAP2_VERTEX_3);
    glNewList(list + 1, GL_COMPILE);
    patch();
    glEndList();

    for (int i = 0; i < 3; i++) {
        glViewport(128*i, 0, 128, 128);
        glDisable(GL_MAP2_VERTEX_3);
        if (i == 0)
            patch();
        else
            glCallList(list + i - 1);
        glReadPixels(128*i + 64, 64, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, pixel);
        red[i] = pixel[0];
    }
    GLenum error = glGetError();
    glDeleteLists(list, 2);
    printf("center red (direct, list, pre-enabled list): %u %u %u, GL error 0x%x\n",
           red[0], red[1], red[2], error);
    return error || red[0] != 255 || red[1] != 255 || red[2] != 255;
}

#ifdef __EMSCRIPTEN__
int main(void)
{
    EmscriptenWebGLContextAttributes attrs;
    emscripten_webgl_init_context_attributes(&attrs);
    attrs.majorVersion = 2;
    emscripten_set_canvas_element_size("#canvas", 384, 128);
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
    glutInitWindowSize(384, 128);
    glutCreateWindow("glEvalMesh2 in GL_COMPILE");
    glutDisplayFunc(display);
    glutMainLoop();
    return 2;
}
#endif
