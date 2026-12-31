#ifndef ANIME4K_H
#define ANIME4K_H

#include <EGL/egl.h>
#include <GLES3/gl3.h>
#include <atomic>
#include <string>
#include <vector>

class Anime4K {
public:
  Anime4K();
  ~Anime4K();

  bool init(const std::vector<std::string> &shader_paths);
  void get_output_size(int in_w, int in_h, int &out_w, int &out_h) const;
  bool process(int in_w, int in_h, const unsigned char *in_rgba,
               int &out_w, int &out_h, unsigned char *out_rgba,
               const std::atomic<bool> *abort_ptr = nullptr);

private:
  struct ShaderPass {
    std::string desc;
    std::vector<std::string> binds;
    std::string save;
    int scale_w = 1;
    int scale_h = 1;
    int components = 4;
    bool clear_temps_after = false;
    bool is_final_pass = false;
    GLuint program = 0;
  };

  bool ensure_egl_current();
  void release_egl_current();
  void term_egl();
  bool parse_shader_file(const std::string &path,
                         std::vector<std::pair<ShaderPass, std::string>> &out_passes);
  GLuint compile_pass_program(const ShaderPass &pass, const std::string &body_glsl);
  void setup_quad();

  EGLDisplay display = EGL_NO_DISPLAY;
  EGLContext context = EGL_NO_CONTEXT;
  EGLSurface surface = EGL_NO_SURFACE;
  GLuint quad_vbo = 0;
  GLuint quad_vao = 0;
  std::vector<ShaderPass> passes;
  int total_scale_w = 2;
  int total_scale_h = 2;
  GLint max_texture_size = 4096;
  bool supports_fp16_fbo = false;
  bool initialized = false;
};

#endif // ANIME4K_H
