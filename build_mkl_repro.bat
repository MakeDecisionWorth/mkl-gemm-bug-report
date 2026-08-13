@echo off
setlocal
set "OA=C:\Program Files (x86)\Intel\oneAPI"
set "ICX=%OA%\compiler\latest\bin\icx.exe"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
call "%~dp0oneapi_env.bat"
rem %~dp0 ends in a backslash, which would escape the closing quote of /Fo"..." - name the
rem object file explicitly instead, same as build_repro.bat.
set "D=%~dp0"
set "D=%D:~0,-1%"
"%ICX%" /nologo /utf-8 /EHsc /MD /O2 /std:c++17 -fsycl -fsycl-targets=spir64_gen ^
  -Xsycl-target-backend "-device dg2" ^
  /Fo"%D%\mkl_gemm_repro.obj" /Fe"%D%\mkl_gemm_repro.exe" "%D%\mkl_gemm_repro.cc" ^
  /link mkl_sycl_blas_dll.lib mkl_intel_ilp64_dll.lib mkl_intel_thread_dll.lib mkl_core_dll.lib || exit /b 1
echo === MKL REPRO BUILD OK ===
