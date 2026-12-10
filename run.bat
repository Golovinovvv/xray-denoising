@echo off
chcp 65001 > nul
title Рабочая станция рентгенографии
start http://127.0.0.1:7860
python app.py
pause