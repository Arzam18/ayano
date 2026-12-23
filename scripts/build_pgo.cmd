@echo off
rem Profile-guided build: it builds, measures with bench and builds again, optimizing
rem the paths that are used most. Result: build\pgo\ayano.exe
setlocal
set "ROOT=%~dp0.."
set "BUILD=%ROOT%\build\pgo"
call "%~dp0vs.cmd" cmake -S "%ROOT%" -B "%BUILD%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DAYANO_NATIVE=ON -DAYANO_HIDDEN=1024 -DAYANO_PGO=GENERATE
if errorlevel 1 exit /b 1
call "%~dp0vs.cmd" cmake --build "%BUILD%" --target ayano
if errorlevel 1 exit /b 1
call "%~dp0vs.cmd" "%BUILD%\ayano.exe" bench 14
if errorlevel 1 exit /b 1
call "%~dp0vs.cmd" cmake -S "%ROOT%" -B "%BUILD%" -DAYANO_PGO=USE
if errorlevel 1 exit /b 1
call "%~dp0vs.cmd" cmake --build "%BUILD%" --target ayano
exit /b %ERRORLEVEL%
