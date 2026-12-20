@echo off
rem Builds engine\desktop_ruby.exe, the copy of Ruby the desktop runs. Unlike ruby.exe it is not
rem tuned to this laptop's processor (-march=native), so it runs on any CPU with AVX2.
rem Build it from the same source as ruby.exe, or the two computers play different Rubys:
rem     build_desktop.bat C:\path\to\Ruby\engine
rem With no argument it uses ..\engine. Check with "bench" that both give the same node count.
setlocal
set OUT=%~dp0..\engine\desktop_ruby.exe
set SRC=%~1
if "%SRC%"=="" set SRC=%~dp0..\engine
cd /d "%SRC%" || exit /b 1
gcc -std=gnu11 -Ifathom -O3 -march=x86-64-v3 -flto -w -c fathom\tbprobe.c -o "%TEMP%\desktop_tbprobe.o" || goto failed
g++ -std=c++17 -Ifathom -O3 -march=x86-64-v3 -flto -static -pthread main.cpp board.cpp nnue.cpp book.cpp tablebase.cpp syzygy.cpp search.cpp "%TEMP%\desktop_tbprobe.o" -o "%OUT%" -lwinhttp || goto failed
echo Built %OUT% from %SRC%
exit /b 0
:failed
echo Build FAILED.
exit /b 1
