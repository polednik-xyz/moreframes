; "Delete the application data" in the uninstaller also removes what the app downloaded (about 5 GB).
; Only the app's own files, and with rmdir: RMDir /r would also empty a folder that a link in there points to.
!macro REMOVE_DOWNLOADED name
  nsExec::Exec '"$SYSDIR\cmd.exe" /c rmdir /s /q "$PROFILE\.moreframes\${name}"'
  Pop $0
!macroend

!macro NSIS_HOOK_POSTUNINSTALL
  ${If} $DeleteAppDataCheckboxState = 1
  ${AndIf} $UpdateMode <> 1
    !insertmacro REMOVE_DOWNLOADED python
    !insertmacro REMOVE_DOWNLOADED python-new
    !insertmacro REMOVE_DOWNLOADED python-old
    !insertmacro REMOVE_DOWNLOADED bin
    !insertmacro REMOVE_DOWNLOADED cache
    !insertmacro REMOVE_DOWNLOADED downloads
    Delete "$PROFILE\.moreframes\runtime.txt"
    Delete "$PROFILE\.moreframes\worker.log"
    Delete "$PROFILE\.moreframes\ffmpeg.log"
    RMDir "$PROFILE\.moreframes" ; only if nothing else is in it
  ${EndIf}
!macroend
