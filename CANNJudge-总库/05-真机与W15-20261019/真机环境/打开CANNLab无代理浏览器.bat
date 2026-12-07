@echo off
chcp 65001 >nul
rem ===========================================================================
rem  CANNLab dedicated no-proxy browser launcher.
rem  Real logic: CANNLab-browser-launcher.ps1 (auto CDN DNS fix).
rem  Troubleshooting: Desktop\CANNLab-troubleshooting-20261019.md
rem ===========================================================================
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0CANNLab-browser-launcher.ps1" %*
if errorlevel 1 pause
