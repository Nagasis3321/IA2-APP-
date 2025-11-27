# 📤 Guía para Hacer Push al Repositorio

## 🔍 Verificar Estado Actual

Primero, verifica el estado de tu repositorio:

```bash
git status
```

Si muestra "working tree clean", todos los cambios están commiteados.

## 📋 Pasos para Hacer Push

### 1. Verificar que hay un Repositorio Remoto

```bash
git remote -v
```

Si no muestra nada, necesitas agregar un remoto.

### 2. Agregar Repositorio Remoto (si no existe)

#### Opción A: GitHub

```bash
# Reemplaza USERNAME y REPO_NAME con tus datos
git remote add origin https://github.com/USERNAME/REPO_NAME.git

# O si usas SSH:
git remote add origin git@github.com:USERNAME/REPO_NAME.git
```

#### Opción B: GitLab

```bash
git remote add origin https://gitlab.com/USERNAME/REPO_NAME.git
```

#### Opción C: Otro servidor Git

```bash
git remote add origin URL_DEL_REPOSITORIO
```

### 3. Verificar el Remoto Agregado

```bash
git remote -v
```

Deberías ver algo como:
```
origin  https://github.com/USERNAME/REPO_NAME.git (fetch)
origin  https://github.com/USERNAME/REPO_NAME.git (push)
```

### 4. Hacer Push al Repositorio

#### Primera vez (si es la primera vez que haces push):

```bash
# Para la rama master
git push -u origin master

# O si tu rama se llama main:
git push -u origin main
```

El flag `-u` (o `--set-upstream`) configura la rama para futuros pushes.

#### Pushs subsecuentes:

```bash
# Si ya configuraste el upstream, simplemente:
git push

# O explícitamente:
git push origin master
# o
git push origin main
```

## 🔄 Flujo Completo de Trabajo

### Si tienes cambios sin commitear:

```bash
# 1. Ver qué archivos cambiaron
git status

# 2. Agregar archivos al staging
git add .

# 3. Hacer commit
git commit -m "Versión final para examen: Reorganización, pantalla completa y documentación"

# 4. Hacer push
git push
```

### Si ya está todo commiteado:

```bash
# Simplemente hacer push
git push
```

## 🚨 Solución de Problemas

### Error: "remote origin already exists"

Si el remoto ya existe pero quieres cambiarlo:

```bash
# Eliminar el remoto actual
git remote remove origin

# Agregar el nuevo
git remote add origin URL_NUEVA
```

### Error: "failed to push some refs"

Esto significa que el remoto tiene commits que no tienes localmente:

```bash
# Primero hacer pull (traer cambios remotos)
git pull origin master --rebase

# O si prefieres merge:
git pull origin master

# Luego hacer push
git push
```

### Error: "authentication failed"

Necesitas configurar autenticación:

**Para HTTPS:**
- GitHub: Usa Personal Access Token en lugar de contraseña
- GitLab: Similar, usa token de acceso

**Para SSH:**
- Asegúrate de tener tu clave SSH configurada
- Verifica: `ssh -T git@github.com`

### Cambiar URL del Remoto

```bash
# Ver URL actual
git remote get-url origin

# Cambiar URL
git remote set-url origin NUEVA_URL
```

## 📝 Comandos Útiles

```bash
# Ver historial de commits
git log --oneline

# Ver diferencias antes de commitear
git diff

# Ver qué archivos están en staging
git status

# Deshacer cambios en un archivo (antes de add)
git checkout -- archivo.py

# Deshacer add (quitar del staging)
git reset HEAD archivo.py

# Ver branches
git branch

# Crear nueva branch
git branch nombre-branch

# Cambiar de branch
git checkout nombre-branch
```

## ✅ Checklist Antes de Push

- [ ] Todos los cambios están commiteados (`git status` limpio)
- [ ] El remoto está configurado (`git remote -v`)
- [ ] Has probado que la aplicación funciona (`python inicio.py`)
- [ ] El mensaje de commit es descriptivo
- [ ] No hay archivos sensibles (contraseñas, tokens) en el código

## 🎯 Ejemplo Completo

```bash
# 1. Verificar estado
git status

# 2. Si hay cambios, agregarlos
git add .

# 3. Hacer commit
git commit -m "Versión final: Reorganización completa del proyecto con documentación"

# 4. Verificar remoto
git remote -v

# 5. Si no hay remoto, agregarlo
git remote add origin https://github.com/tu-usuario/tu-repo.git

# 6. Hacer push
git push -u origin master
```

## 📚 Recursos Adicionales

- [Documentación oficial de Git](https://git-scm.com/doc)
- [GitHub Guides](https://guides.github.com/)
- [GitLab Documentation](https://docs.gitlab.com/)

---

**Nota:** Asegúrate de tener permisos de escritura en el repositorio remoto antes de hacer push.

