@echo off
rem Local build with Meson: build\dpid.dll (x64, static runtime).
rem Uses meson and ninja from PATH, else the ones of F:\Python4Claude (pip install meson ninja).
rem Compiler: clang-cl from PATH or F:\Python4Claude\llvm\bin, else MSVC.
rem Optional first argument: build directory (default build); MESON_ARGS adds options to meson setup.
setlocal
cd /d "%~dp0"
set "BUILDDIR=%~1"
if "%BUILDDIR%"=="" set "BUILDDIR=build"
where meson >nul 2>nul || set "PATH=F:\Python4Claude\Scripts;F:\Python4Claude\Lib\site-packages\bin;%PATH%"
where ninja >nul 2>nul || set "PATH=F:\Python4Claude\Scripts;F:\Python4Claude\Lib\site-packages\bin;%PATH%"
where clang-cl >nul 2>nul || if exist F:\Python4Claude\llvm\bin\clang-cl.exe set "PATH=F:\Python4Claude\llvm\bin;%PATH%"
where clang-cl >nul 2>nul && set "CXX=clang-cl"
if not exist %BUILDDIR%\build.ninja (
  meson setup %BUILDDIR% --vsenv -Db_vscrt=mt %MESON_ARGS% || exit /b 1
)
meson compile -C %BUILDDIR% || exit /b 1
