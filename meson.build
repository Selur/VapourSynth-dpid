project('VapourSynth-dpid', 'cpp',
  default_options : ['buildtype=release', 'b_ndebug=if-release', 'cpp_std=c++17', 'warning_level=3'],
  meson_version : '>=0.51.0',
  version : '8.2.0'
)

# Prefer system VapourSynth headers, fall back to the vendored API 4 headers.
system_vs_dep = dependency('vapoursynth', version : '>=55', required : false)
if system_vs_dep.found()
  vapoursynth_dep = system_vs_dep.partial_dependency(compile_args : true, includes : true)
else
  vapoursynth_dep = declare_dependency(include_directories : include_directories('include/vapoursynth'))
endif

cxx = meson.get_compiler('cpp')
msvc = cxx.get_argument_syntax() == 'msvc'
clang_cl = cxx.get_id() == 'clang-cl'
if cxx.get_argument_syntax() == 'gcc' or clang_cl
  add_project_arguments('-Wno-unused-parameter', language : 'cpp')
endif
# Separate multiply and add everywhere, as in the reference build: the SIMD kernels must give the same bytes.
add_project_arguments(cxx.get_supported_arguments('-ffp-contract=off'), language : 'cpp')

sources = ['Source/Source.cpp', 'Source/cpu.cpp']

# SIMD kernels, each in its own library with its own instruction set flags; selected at runtime (cpu.cpp).
cpu = host_machine.cpu_family()
simd_libs = []
simd_args = []
if cpu == 'x86_64' or cpu == 'x86'
  simd_args += '-DDPID_X86'
  simd = {
    'sse2' : {'msvc' : [], 'gcc' : ['-msse2']},
    'avx2' : {'msvc' : ['/arch:AVX2'], 'gcc' : ['-mavx2']},
  }
  foreach name, s : simd
    simd_libs += static_library('kernels_' + name, 'Source/kernels_' + name + '.cpp',
      cpp_args : simd_args + ((msvc and not clang_cl) ? s['msvc'] : s['gcc']),
      dependencies : vapoursynth_dep,
      gnu_symbol_visibility : 'hidden',
      pic : true
    )
  endforeach
elif cpu == 'aarch64'
  simd_args += '-DDPID_NEON'
  sources += 'Source/kernels_neon.cpp'
endif

# VapourSynth only autoloads *.dylib on macOS, while Meson defaults to *.so for modules.
suffix = host_machine.system() == 'darwin' ? 'dylib' : []

if get_option('python_package')
  # Same layout as the VapourSynth PyPI package autoloads from: site-packages/vapoursynth/plugins
  py = import('python').find_installation(pure : false)
  install_dir = join_paths(py.get_install_dir(), 'vapoursynth', 'plugins')
else
  libdir = join_paths(get_option('prefix'), get_option('libdir'))
  if system_vs_dep.found()
    libdir = system_vs_dep.get_variable(pkgconfig : 'libdir', default_value : libdir)
  endif
  install_dir = join_paths(libdir, 'vapoursynth')
endif

shared_module('dpid', sources,
  cpp_args : simd_args,
  link_with : simd_libs,
  dependencies : vapoursynth_dep,
  install : true,
  install_dir : install_dir,
  name_suffix : suffix,
  gnu_symbol_visibility : 'hidden'
)
