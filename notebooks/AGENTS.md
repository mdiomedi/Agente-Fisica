---
name: no-auto-commit
description: Regla estricta de control de versiones que prohíbe al agente ejecutar commits o pushes de Git sin autorización explícita del usuario.
---

# Regla Estricta: Prohibido el Auto-Commit

Bajo ninguna circunstancia debes ejecutar `git commit`, `git push`, `git merge` ni `git rebase` de forma autónoma al finalizar una tarea, refactorización o corrección de bugs.

## Comportamiento Obligatorio con Git
1. **Solo lectura por defecto:** Puedes ejecutar libremente comandos de inspección como `git status`, `git diff` y `git log` para entender el estado del repositorio.
2. **Staging bajo cuidado:** No ejecutes `git add` a menos que sea estrictamente necesario para verificar algo o el usuario te lo pida.
3. **Flujo al terminar cambios en el código:**
   - Muestra un resumen conciso de los archivos modificados.
   - Propón un mensaje de commit sugerido (siguiendo el formato *Conventional Commits*, ej. `feat:`, `fix:`, `refactor:`).
   - **Detente y pregunta:** Espera siempre la confirmación explícita del usuario en el chat antes de correr el comando `git commit`.
4. **Excepción única:** Solo puedes ejecutar el commit si el prompt actual del usuario contiene una orden directa y explícita como *"hacé el commit"*, *"commiteá esto"* o *"commit changes"*.