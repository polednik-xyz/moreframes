; "Delete the application data" in the uninstaller also removes what the app downloaded (about 5 GB).
!macro NSIS_HOOK_POSTUNINSTALL
  ${If} $DeleteAppDataCheckboxState = 1
  ${AndIf} $UpdateMode <> 1
    RMDir /r "$PROFILE\.moreframes"
  ${EndIf}
!macroend
