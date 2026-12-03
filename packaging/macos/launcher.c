#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(int argc, char **argv) {
    char executable[PATH_MAX], directory[PATH_MAX];
    uint32_t size = sizeof(executable);
    if (_NSGetExecutablePath(executable, &size) || !realpath(executable, directory)) return 1;
    *strrchr(directory, '/') = '\0';
    if (chdir(directory) || chdir("../Resources")) return 1;

    // Keep the bundle's main executable running to receive LaunchServices events.
    // Use the standalone interpreter's path for CPython and backend subprocesses.
    char python_path[PATH_MAX];
    if (!realpath("runtime/bin/python3.10", python_path)) {
        perror("MeteorCraft Python");
        return 1;
    }
    void *python = dlopen("./runtime/lib/libpython3.10.dylib", RTLD_NOW | RTLD_GLOBAL);
    if (!python) {
        fprintf(stderr, "MeteorCraft Python: %s\n", dlerror());
        return 1;
    }
    int (*python_main)(int, char **) = (int (*)(int, char **))dlsym(python, "Py_BytesMain");
    if (!python_main) {
        fprintf(stderr, "MeteorCraft Python: %s\n", dlerror());
        return 1;
    }
    char **args = calloc(argc + 4, sizeof(*args));
    if (!args) return 1;
    args[0] = python_path;
    args[1] = "-E";
    args[2] = "-B";
    args[3] = "launch.py";
    for (int i = 1; i < argc; i++) args[i + 3] = argv[i];
    int status = python_main(argc + 3, args);
    free(args);
    return status;
}
