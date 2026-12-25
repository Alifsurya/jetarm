@echo off
rem JetArm Sorting Simulator (laptop, SIMULATION ONLY): double-click to start.
setlocal
cd /d "%~dp0"
set "ACT="
for %%D in ("%USERPROFILE%\miniconda3" "%USERPROFILE%\anaconda3" "%USERPROFILE%\miniforge3" "%LOCALAPPDATA%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%ProgramData%\miniconda3" "%ProgramData%\anaconda3") do if not defined ACT if exist "%%~D\envs\jetarm-sim\python.exe" set "ACT=%%~D\Scripts\activate.bat"
if not defined ACT (
    echo Conda environment "jetarm-sim" not found. See docs\simulation.md.
    goto fail
)
call "%ACT%" jetarm-sim
if errorlevel 1 goto fail
if /i not "%CONDA_DEFAULT_ENV%"=="jetarm-sim" (
    echo Could not activate "jetarm-sim".
    goto fail
)
echo Starting the simulator. Keep this window open; closing it ends the simulator.
python simulate_3d.py --app
if errorlevel 1 goto fail
exit /b 0
:fail
echo.
echo The simulator did not start or ended with an error (see above).
pause
exit /b 1
