Unicode true
Name "DAIS"
OutFile "${OUT}"
InstallDir "$LOCALAPPDATA\Programs\DAIS"
RequestExecutionLevel user
SetCompressor /SOLID lzma
!define UN "Software\Microsoft\Windows\CurrentVersion\Uninstall\DAIS"
Icon "${SRC}/app/static/logo.ico"
UninstallIcon "${SRC}/app/static/logo.ico"
Page directory "" "" DirLeave
Page instfiles
UninstPage uninstConfirm
UninstPage instfiles
; always install into a DAIS folder, so uninstall never touches other files
Function DirLeave
  StrCpy $0 $INSTDIR "" -5
  StrCmp $0 "\DAIS" +2
  StrCpy $INSTDIR "$INSTDIR\DAIS"
FunctionEnd
Section
  SetOutPath "$INSTDIR"
  File /r "${SRC}/*"
  SetOutPath "$INSTDIR\app"
  CreateShortcut "$SMPROGRAMS\DAIS.lnk" "$INSTDIR\python\pythonw.exe" '"$INSTDIR\app\launch.pyw"' "$INSTDIR\app\static\logo.ico"
  CreateShortcut "$DESKTOP\DAIS.lnk" "$INSTDIR\python\pythonw.exe" '"$INSTDIR\app\launch.pyw"' "$INSTDIR\app\static\logo.ico"
  WriteUninstaller "$INSTDIR\uninstall.exe"
  WriteRegStr HKCU "${UN}" "DisplayName" "DAIS"
  WriteRegStr HKCU "${UN}" "UninstallString" '"$INSTDIR\uninstall.exe"'
SectionEnd
Section "Uninstall"
  Delete "$SMPROGRAMS\DAIS.lnk"
  Delete "$DESKTOP\DAIS.lnk"
  RMDir /r "$INSTDIR\app"
  RMDir /r "$INSTDIR\python"
  Delete "$INSTDIR\uninstall.exe"
  RMDir "$INSTDIR"
  DeleteRegKey HKCU "${UN}"
SectionEnd
