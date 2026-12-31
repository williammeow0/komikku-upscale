#include "anime4k.h"

#include <android/log.h>
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <unordered_map>

#define A4K_TAG "Anime4KCNN"
#define A4K_LOGD(...) __android_log_print(ANDROID_LOG_DEBUG, A4K_TAG, __VA_ARGS__)
#define A4K_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, A4K_TAG, __VA_ARGS__)

namespace {

const char *kVertexShader = R"glsl(#version 300 es
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aTexCoord;
out vec2 vTexCoord;
void main() {
    gl_Position = vec4(aPos, 0.0, 1.0);
    vTexCoord = aTexCoord;
}
)glsl";

std::string trim(const std::string &s) {
  size_t b = 0;
  while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  size_t e = s.size();
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return s.substr(b, e - b);
}

int parse_scale_expr(const std::string &expr) {
  // Handles MPV expressions like "MAIN.w", "conv2d_last_tf.w 2 *"
  if (expr.find("2 *") != std::string::npos || expr.find("* 2") != std::string::npos) {
    return 2;
  }
  return 1;
}

struct TexEntry {
  GLuint tex = 0;
  int w = 0;
  int h = 0;
  GLenum internal_format = GL_RGBA16F;
};

GLuint create_texture(int w, int h, GLenum internal_format, const void *rgba_u8_data) {
  GLuint tex = 0;
  glGenTextures(1, &tex);
  glBindTexture(GL_TEXTURE_2D, tex);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
  if (internal_format == GL_RGBA16F) {
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, w, h, 0, GL_RGBA, GL_HALF_FLOAT, nullptr);
  } else {
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba_u8_data);
  }
  return tex;
}

}  // namespace

Anime4K::Anime4K() = default;

Anime4K::~Anime4K() {
  term_egl();
}

bool Anime4K::ensure_egl_current() {
  if (!initialized) return false;
  if (eglGetCurrentContext() == context && eglGetCurrentSurface(EGL_DRAW) == surface) {
    return true;
  }
  if (!eglMakeCurrent(display, surface, surface, context)) {
    A4K_LOGE("eglMakeCurrent failed: 0x%x", eglGetError());
    return false;
  }
  return true;
}

void Anime4K::release_egl_current() {
  if (display != EGL_NO_DISPLAY) {
    eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
  }
}

void Anime4K::term_egl() {
  if (!initialized) return;
  if (ensure_egl_current()) {
    for (auto &p : passes) {
      if (p.program) {
        glDeleteProgram(p.program);
        p.program = 0;
      }
    }
    passes.clear();
    if (quad_vbo) glDeleteBuffers(1, &quad_vbo);
    if (quad_vao) glDeleteVertexArrays(1, &quad_vao);
    quad_vbo = 0;
    quad_vao = 0;
    release_egl_current();
  }
  if (context != EGL_NO_CONTEXT) eglDestroyContext(display, context);
  if (surface != EGL_NO_SURFACE) eglDestroySurface(display, surface);
  if (display != EGL_NO_DISPLAY) eglTerminate(display);
  display = EGL_NO_DISPLAY;
  context = EGL_NO_CONTEXT;
  surface = EGL_NO_SURFACE;
  initialized = false;
}

void Anime4K::setup_quad() {
  const float vertices[] = {
      -1.0f,  1.0f, 0.0f, 1.0f,
      -1.0f, -1.0f, 0.0f, 0.0f,
       1.0f,  1.0f, 1.0f, 1.0f,
       1.0f, -1.0f, 1.0f, 0.0f,
  };
  glGenVertexArrays(1, &quad_vao);
  glGenBuffers(1, &quad_vbo);
  glBindVertexArray(quad_vao);
  glBindBuffer(GL_ARRAY_BUFFER, quad_vbo);
  glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);
  glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), nullptr);
  glEnableVertexAttribArray(0);
  glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float),
                        reinterpret_cast<void *>(2 * sizeof(float)));
  glEnableVertexAttribArray(1);
}

bool Anime4K::parse_shader_file(
    const std::string &path,
    std::vector<std::pair<ShaderPass, std::string>> &out_passes) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    A4K_LOGE("Failed to open shader file: %s", path.c_str());
    return false;
  }

  bool in_pass = false;
  ShaderPass current;
  std::ostringstream body;

  auto flush_pass = [&]() {
    if (!in_pass) return;
    if (current.save.empty()) current.save = "MAIN";
    // Ensure MAIN is bound if shader references MAIN_tex without explicit bind
    const std::string code = body.str();
    if (!code.empty()) {
      out_passes.emplace_back(std::move(current), code);
    }
    current = ShaderPass{};
    body.str("");
    body.clear();
  };

  std::string line;
  while (std::getline(ifs, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const std::string t = trim(line);

    if (t.rfind("//!DESC", 0) == 0) {
      flush_pass();
      in_pass = true;
      current = ShaderPass{};
      current.desc = trim(t.substr(7));
      continue;
    }

    if (!in_pass) continue;

    if (t.rfind("//!BIND", 0) == 0) {
      std::string name = trim(t.substr(7));
      if (name == "HOOKED") name = "MAIN";
      if (!name.empty() &&
          std::find(current.binds.begin(), current.binds.end(), name) == current.binds.end()) {
        current.binds.push_back(name);
      }
    } else if (t.rfind("//!SAVE", 0) == 0) {
      current.save = trim(t.substr(7));
    } else if (t.rfind("//!WIDTH", 0) == 0) {
      current.scale_w = parse_scale_expr(t.substr(8));
    } else if (t.rfind("//!HEIGHT", 0) == 0) {
      current.scale_h = parse_scale_expr(t.substr(9));
    } else if (t.rfind("//!COMPONENTS", 0) == 0) {
      const int comp = std::atoi(trim(t.substr(13)).c_str());
      current.components = comp > 0 ? comp : 4;
    } else if (t.rfind("//!", 0) == 0) {
      // Ignore //!HOOK, //!WHEN, etc.
    } else {
      body << line << "\n";
    }
  }
  flush_pass();

  if (out_passes.empty()) {
    A4K_LOGE("No shader passes parsed from %s", path.c_str());
    return false;
  }
  out_passes.back().first.clear_temps_after = true;
  return true;
}

GLuint Anime4K::compile_pass_program(const ShaderPass &pass,
                                     const std::string &body_glsl) {
  std::ostringstream fs;
  fs << "#version 300 es\n";
  fs << "precision highp float;\n";
  fs << "in vec2 vTexCoord;\n";
  fs << "out vec4 fragColor;\n";

  for (const auto &tex : pass.binds) {
    fs << "uniform sampler2D " << tex << "_raw;\n";
    fs << "uniform vec2 " << tex << "_size;\n";
    fs << "uniform vec2 " << tex << "_pt;\n";
    fs << "#define " << tex << "_pos vTexCoord\n";
    fs << "vec4 " << tex << "_tex(vec2 pos) { return texture(" << tex << "_raw, pos); }\n";
    fs << "vec4 " << tex << "_texOff(vec2 off) { return texture(" << tex
       << "_raw, vTexCoord + off * " << tex << "_pt); }\n";
  }

  fs << body_glsl << "\n";
  if (pass.is_final_pass) {
    fs << "void main() {\n";
    fs << "    vec4 c = hook();\n";
    fs << "    fragColor = vec4(clamp(c.rgb, 0.0, 1.0), 1.0);\n";
    fs << "}\n";
  } else {
    fs << "void main() {\n";
    fs << "    fragColor = hook();\n";
    fs << "}\n";
  }

  const std::string fs_str = fs.str();
  auto compile = [](GLenum type, const char *src, const char *desc) -> GLuint {
    GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &src, nullptr);
    glCompileShader(shader);
    GLint status = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &status);
    if (!status) {
      char log[1024];
      glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
      A4K_LOGE("Shader compile failed [%s]: %s", desc, log);
      glDeleteShader(shader);
      return 0;
    }
    return shader;
  };

  GLuint vs = compile(GL_VERTEX_SHADER, kVertexShader, pass.desc.c_str());
  GLuint fsh = compile(GL_FRAGMENT_SHADER, fs_str.c_str(), pass.desc.c_str());
  if (!vs || !fsh) {
    if (vs) glDeleteShader(vs);
    if (fsh) glDeleteShader(fsh);
    return 0;
  }

  GLuint prog = glCreateProgram();
  glAttachShader(prog, vs);
  glAttachShader(prog, fsh);
  glLinkProgram(prog);
  glDeleteShader(vs);
  glDeleteShader(fsh);

  GLint linked = 0;
  glGetProgramiv(prog, GL_LINK_STATUS, &linked);
  if (!linked) {
    char log[1024];
    glGetProgramInfoLog(prog, sizeof(log), nullptr, log);
    A4K_LOGE("Program link failed [%s]: %s", pass.desc.c_str(), log);
    glDeleteProgram(prog);
    return 0;
  }
  return prog;
}

bool Anime4K::init(const std::vector<std::string> &shader_paths) {
  if (initialized) {
    term_egl();
  }
  if (shader_paths.empty()) {
    A4K_LOGE("No Anime4K shader paths provided");
    return false;
  }

  display = eglGetDisplay(EGL_DEFAULT_DISPLAY);
  if (display == EGL_NO_DISPLAY || !eglInitialize(display, nullptr, nullptr)) {
    A4K_LOGE("eglInitialize failed");
    return false;
  }

  const EGLint configAttribs[] = {
      EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
      EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
      EGL_RED_SIZE, 8,
      EGL_GREEN_SIZE, 8,
      EGL_BLUE_SIZE, 8,
      EGL_ALPHA_SIZE, 8,
      EGL_NONE,
  };
  EGLConfig config = nullptr;
  EGLint numConfigs = 0;
  if (!eglChooseConfig(display, configAttribs, &config, 1, &numConfigs) || numConfigs == 0) {
    A4K_LOGE("eglChooseConfig failed");
    eglTerminate(display);
    display = EGL_NO_DISPLAY;
    return false;
  }

  const EGLint pbufferAttribs[] = {EGL_WIDTH, 1, EGL_HEIGHT, 1, EGL_NONE};
  surface = eglCreatePbufferSurface(display, config, pbufferAttribs);
  const EGLint contextAttribs[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
  context = eglCreateContext(display, config, EGL_NO_CONTEXT, contextAttribs);

  if (surface == EGL_NO_SURFACE || context == EGL_NO_CONTEXT ||
      !eglMakeCurrent(display, surface, surface, context)) {
    A4K_LOGE("Failed to create/bind EGL context");
    initialized = true;
    term_egl();
    return false;
  }

  glGetIntegerv(GL_MAX_TEXTURE_SIZE, &max_texture_size);
  if (max_texture_size <= 0) {
    max_texture_size = 4096;
  }

  // Probe GL_RGBA16F renderability (required for signed CNN feature maps)
  {
    GLuint probe_tex = create_texture(4, 4, GL_RGBA16F, nullptr);
    GLuint probe_fbo = 0;
    glGenFramebuffers(1, &probe_fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, probe_fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, probe_tex, 0);
    supports_fp16_fbo = (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &probe_fbo);
    glDeleteTextures(1, &probe_tex);
    glGetError();  // clear any probe error
  }
  if (!supports_fp16_fbo) {
    A4K_LOGE("GPU does not support RGBA16F FBO rendering required by Anime4K CNN");
    release_egl_current();
    initialized = true;
    term_egl();
    return false;
  }

  setup_quad();

  std::vector<std::pair<ShaderPass, std::string>> parsed;
  for (const auto &path : shader_paths) {
    if (!parse_shader_file(path, parsed)) {
      release_egl_current();
      initialized = true;
      term_egl();
      return false;
    }
  }
  if (parsed.empty()) {
    release_egl_current();
    initialized = true;
    term_egl();
    return false;
  }
  parsed.back().first.is_final_pass = true;

  total_scale_w = 1;
  total_scale_h = 1;
  for (auto &item : parsed) {
    ShaderPass &p = item.first;
    p.program = compile_pass_program(p, item.second);
    if (!p.program) {
      release_egl_current();
      initialized = true;
      term_egl();
      return false;
    }
    if (p.save == "MAIN") {
      total_scale_w *= p.scale_w;
      total_scale_h *= p.scale_h;
    }
    passes.push_back(std::move(p));
  }

  release_egl_current();
  initialized = true;
  A4K_LOGD("Anime4K CNN initialized cleanly: %zu passes, scale=%dx%d, max_tex=%d, fp16_fbo=1",
           passes.size(), total_scale_w, total_scale_h, max_texture_size);
  return true;
}

void Anime4K::get_output_size(int in_w, int in_h, int &out_w, int &out_h) const {
  out_w = in_w * total_scale_w;
  out_h = in_h * total_scale_h;
}

bool Anime4K::process(int in_w, int in_h, const unsigned char *in_rgba,
                      int &out_w, int &out_h, unsigned char *out_rgba,
                      const std::atomic<bool> *abort_ptr) {
  if (!initialized || !in_rgba || !out_rgba || in_w <= 0 || in_h <= 0) return false;
  if (abort_ptr && abort_ptr->load()) return false;
  const int expected_out_w = in_w * total_scale_w;
  const int expected_out_h = in_h * total_scale_h;
  if (expected_out_w > max_texture_size || expected_out_h > max_texture_size) {
    A4K_LOGE("Anime4K output %dx%d exceeds GL_MAX_TEXTURE_SIZE (%d)",
             expected_out_w, expected_out_h, max_texture_size);
    return false;
  }
  if (!ensure_egl_current()) return false;

  std::unordered_map<std::string, TexEntry> textures;
  textures["MAIN"] = TexEntry{create_texture(in_w, in_h, GL_RGBA8, in_rgba), in_w, in_h, GL_RGBA8};

  GLuint fbo = 0;
  glGenFramebuffers(1, &fbo);
  glBindVertexArray(quad_vao);

  bool ok = true;
  for (size_t idx = 0; idx < passes.size(); ++idx) {
    if (abort_ptr && abort_ptr->load()) {
      ok = false;
      break;
    }

    const ShaderPass &pass = passes[idx];
    const auto main_it = textures.find("MAIN");
    if (main_it == textures.end()) {
      ok = false;
      break;
    }

    const int target_w = main_it->second.w * pass.scale_w;
    const int target_h = main_it->second.h * pass.scale_h;
    const GLenum target_fmt = pass.is_final_pass ? GL_RGBA8 : GL_RGBA16F;

    // Always render into a fresh destination texture to prevent any read/write FBO feedback loop
    GLuint dst_tex = create_texture(target_w, target_h, target_fmt, nullptr);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, dst_tex, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
      A4K_LOGE("FBO incomplete at pass %zu (%s) %dx%d", idx, pass.desc.c_str(), target_w, target_h);
      glDeleteTextures(1, &dst_tex);
      ok = false;
      break;
    }

    glViewport(0, 0, target_w, target_h);
    glUseProgram(pass.program);

    for (size_t bi = 0; bi < pass.binds.size(); ++bi) {
      const std::string &bname = pass.binds[bi];
      const auto it = textures.find(bname);
      if (it == textures.end()) {
        A4K_LOGE("Missing bound texture '%s' at pass %zu (%s)",
                 bname.c_str(), idx, pass.desc.c_str());
        ok = false;
        break;
      }
      glActiveTexture(static_cast<GLenum>(GL_TEXTURE0 + bi));
      glBindTexture(GL_TEXTURE_2D, it->second.tex);

      const GLint loc_raw = glGetUniformLocation(pass.program, (bname + "_raw").c_str());
      if (loc_raw >= 0) glUniform1i(loc_raw, static_cast<GLint>(bi));
      const GLint loc_size = glGetUniformLocation(pass.program, (bname + "_size").c_str());
      if (loc_size >= 0) {
        glUniform2f(loc_size, static_cast<float>(it->second.w), static_cast<float>(it->second.h));
      }
      const GLint loc_pt = glGetUniformLocation(pass.program, (bname + "_pt").c_str());
      if (loc_pt >= 0) {
        glUniform2f(loc_pt, 1.0f / static_cast<float>(it->second.w),
                    1.0f / static_cast<float>(it->second.h));
      }
    }
    if (!ok) {
      glDeleteTextures(1, &dst_tex);
      break;
    }

    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

    // Replace previous texture for pass.save (if any)
    auto prev_it = textures.find(pass.save);
    if (prev_it != textures.end()) {
      glDeleteTextures(1, &prev_it->second.tex);
    }
    textures[pass.save] = TexEntry{dst_tex, target_w, target_h, target_fmt};

    // Free intermediate feature maps at the end of each shader file to minimize peak VRAM
    if (pass.clear_temps_after && !pass.is_final_pass) {
      for (auto it = textures.begin(); it != textures.end();) {
        if (it->first != "MAIN") {
          glDeleteTextures(1, &it->second.tex);
          it = textures.erase(it);
        } else {
          ++it;
        }
      }
    }
  }

  if (ok) {
    const auto final_it = textures.find("MAIN");
    if (final_it != textures.end()) {
      out_w = final_it->second.w;
      out_h = final_it->second.h;
      glBindFramebuffer(GL_FRAMEBUFFER, fbo);
      glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                             final_it->second.tex, 0);
      glPixelStorei(GL_PACK_ALIGNMENT, 1);
      glReadPixels(0, 0, out_w, out_h, GL_RGBA, GL_UNSIGNED_BYTE, out_rgba);
    } else {
      ok = false;
    }
  }

  const GLenum err = glGetError();
  glBindFramebuffer(GL_FRAMEBUFFER, 0);
  glDeleteFramebuffers(1, &fbo);
  for (auto &kv : textures) {
    glDeleteTextures(1, &kv.second.tex);
  }
  release_egl_current();

  if (!ok || err != GL_NO_ERROR) {
    if (!abort_ptr || !abort_ptr->load()) {
      A4K_LOGE("Anime4K CNN process failed: ok=%d glErr=0x%x", ok ? 1 : 0, err);
    }
    return false;
  }
  return true;
}
