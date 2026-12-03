# Especificación de la interfaz del Agente de Cinemática

## Objetivo

La interfaz de referencia está implementada en [`frontend/app.py`](frontend/app.py) y su tema en [`.streamlit/config.toml`](.streamlit/config.toml). Este documento describe su estructura, estilo visual y experiencia de uso para trasladarlos a una versión más avanzada del proyecto.

**La rama avanzada es la fuente de verdad para la funcionalidad.** El objetivo es incorporar en ella la presentación y organización de esta interfaz, no reemplazar su lógica ni eliminar capacidades nuevas. Adaptar los controles y las pantallas a las funciones que ya existan en la rama avanzada.

## Principios de diseño

- Presentar un flujo de trabajo guiado y fácil de seguir, en vez de exponer todas las opciones de golpe.
- Mantener separados el análisis de videos reales, la demostración sintética y la guía de uso.
- Mostrar claramente el estado del análisis, los parámetros importantes y los resultados.
- Usar unidades físicas e incertidumbres junto a las magnitudes; evitar números sin contexto.
- Mantener una estética técnica, limpia y oscura, con acentos cian.
- Reutilizar componentes visuales para que la demo y el análisis real presenten resultados de la misma manera.

## Estructura general de la página

### Barra lateral de configuración

La barra lateral agrupa opciones globales que afectan al análisis:

1. **Método de seguimiento**
   - Selector entre detección por color HSV y YOLO.
   - Si YOLO no está disponible, informar al usuario y evitar que inicie un análisis que no puede ejecutarse.
   - Cuando corresponda, explicar brevemente cuándo conviene cada método.

2. **Color del marcador**
   - Selector de colores predefinidos: rojo, naranja, verde, azul y personalizado.
   - Para el modo personalizado, mostrar controles separados para límites HSV inferiores y superiores.

3. **Escala activa**
   - Campo para la distancia de referencia en píxeles.
   - Campo para la longitud real en metros.
   - Mostrar la escala calculada y su incertidumbre propagada.

4. **Comparación con Tracker**
   - Permitir cargar un archivo `.txt` o `.csv` de referencia.
   - Es una función opcional; su ausencia no debe impedir el análisis.

5. **Ajustes avanzados**
   - Mantener plegados por defecto los ajustes menos frecuentes.
   - Incluir incertidumbres de medición y parámetros del filtro Savitzky–Golay cuando sean aplicables.

### Encabezado principal

En la parte superior del contenido, mostrar una tarjeta destacada con:

- Nombre de la aplicación: **Agente de Cinemática y Visión por Computadora**.
- Una frase breve que resuma su capacidad: seguimiento, calibración, análisis cinemático y validación.

### Navegación principal

Debajo del encabezado, organizar la aplicación en tres secciones:

1. **Analizar video real**
2. **Demo sintética interactiva**
3. **Guía rápida**

Mantener estas áreas claramente diferenciadas. Los resultados del análisis real y de la demo deben conservar su propio estado.

## Pestaña «Analizar video real»

### Flujo guiado

Mostrar una barra visual de cuatro etapas:

1. Cargar video
2. Calibrar escala
3. Procesar
4. Resultados

La etapa activa debe destacarse; las ya completadas deben marcarse como terminadas. Si la interfaz es estrecha, distribuir las etapas en dos filas.

### Carga y selección del video

- Aceptar videos `.mp4`, `.avi` y `.mov`.
- Permitir arrastrar y soltar un archivo o seleccionarlo desde el explorador.
- Si ya hay videos cargados, permitir elegir uno existente.
- Una vez seleccionado, mostrar metadatos en pequeñas etiquetas: nombre, resolución, cantidad de cuadros, FPS y duración.
- Al cambiar de video, reiniciar los puntos de calibración y los resultados asociados al video anterior.

### Calibración y vista previa

Presentar esta etapa en un panel desplegable, para mantener el flujo compacto. Debe contener:

- Vista del cuadro actual del video.
- Controles para avanzar o retroceder un cuadro, avanzar o retroceder diez cuadros y seleccionar un cuadro mediante un deslizador.
- Indicador del número de cuadro y su tiempo.
- Interacción sobre la imagen para marcar los dos extremos del patrón de referencia.
- Indicadores visuales para P1, P2, la distancia medida y el punto que se está seleccionando.
- Botones para elegir qué punto modificar y reiniciar la selección.
- Campo para introducir la longitud real del patrón.
- Métrica visible de escala en `px/m`, con incertidumbre.

Al hacer clic en la imagen, convertir las coordenadas del tamaño mostrado a las coordenadas reales del cuadro antes de guardar el punto.

En modo HSV, incluir una vista previa de la detección antes de procesar el video completo:

- Botón para intentar detectar automáticamente el color del marcador.
- Opción para elegir el color haciendo clic en el marcador.
- Imagen de previsualización con la máscara resaltada y el centroide detectado.
- Mensaje visible cuando no se encuentre ningún marcador.
- Texto breve con la posición y, cuando aplique, el área y la incertidumbre estimada.

En modo YOLO, indicar que la vista previa HSV no aplica y explicar que la detección se ejecutará durante el análisis.

### Inicio del procesamiento

- Botón principal y prominente para iniciar el análisis.
- Mostrar progreso y mensajes de estado mientras se ejecuta.
- Presentar los errores en la interfaz si el proceso falla.
- Ofrecer una acción para limpiar los resultados y volver a procesar.

### Resultados

Reutilizar un único componente de resultados para los videos reales y la demo, cambiando únicamente los datos.

Primero, mostrar alertas de diagnóstico para la validez de perspectiva y la proporción de cuadros detectados. Distinguir visualmente estados satisfactorios y advertencias.

Después, presentar cuatro métricas principales en una fila:

- Velocidad angular `ω`, incertidumbre y `R²`.
- Radio medio `R` e incertidumbre.
- Aceleración centrípeta y comparación con `ω²·R`.
- Escala calibrada e incertidumbre.

Organizar el contenido detallado en tres subtabs:

1. **Video anotado**
   - Reproductor del video generado.
   - Leyenda de los vectores y la trayectoria.
   - Centro ajustado, FPS y resolución.
   - Botón para descargar el video.

2. **Dashboard cinemático**
   - Mostrar el gráfico generado y permitir descargarlo como imagen.

3. **Validación vs. Tracker**
   - Si no se proporcionó referencia, explicar cómo cargarla.
   - Si hay comparación, mostrar métricas como RMSE, MAE, error relativo y sesgo.
   - Mostrar gráficos de residuos para radio y velocidad angular.

## Pestaña «Demo sintética interactiva»

- Explicar que es un laboratorio virtual y que no modifica la calibración del análisis real.
- Presentar en una fila los controles principales de la simulación: radio, velocidad angular, duración y ruido.
- Usar un botón principal para generar la simulación y ejecutar el pipeline.
- Mostrar progreso y errores durante la ejecución.
- Ofrecer una acción para limpiar los resultados de la demo.
- Cuando termina, mostrar los mismos diagnósticos, métricas y subtabs de resultados del análisis real.

En la versión de referencia, la demo compara los resultados contra un ground truth. En la rama avanzada, conectar este flujo con el mecanismo de simulación y validación que ya exista.

## Pestaña «Guía rápida»

Usar dos columnas:

- **Cómo usar con un video real:** instrucciones numeradas para cargar, calibrar, comprobar la detección, añadir una referencia opcional y ejecutar.
- **Qué valida el agente:** resumen de los controles físicos o análisis disponibles en la versión avanzada.

## Apariencia visual

El tema de referencia está configurado en [`.streamlit/config.toml`](.streamlit/config.toml):

- Fondo principal: `#0B1120`.
- Fondo secundario: `#111827`.
- Cian de énfasis: `#38BDF8`.
- Texto: `#F1F5F9`.
- Tipografía sans serif.
- Tema oscuro.

La implementación complementa el tema con CSS para:

- Limitar el ancho del contenido y darle espacio vertical.
- Usar una tarjeta de bienvenida con degradado y borde redondeado.
- Diferenciar pasos activos, completados y pendientes.
- Presentar mensajes de estado en tarjetas tipo píldora.
- Dar formato de tarjetas a las métricas.
- Aplicar un borde punteado cian y un fondo oscuro al área de carga, con cambio visual al pasar el cursor.
- Adaptar la barra de progreso a pantallas más estrechas.

Priorizar componentes nativos del framework cuando sea posible; replicar el aspecto y la jerarquía visual sin depender de selectores frágiles si la aplicación se migra a otra tecnología.

## Estado e interacción

La interfaz de referencia conserva en el estado de sesión los puntos de calibración, el cuadro seleccionado, el color y sus límites HSV, el video activo y los resultados. Para la migración:

- Mantener la selección del usuario entre actualizaciones de la interfaz.
- Separar el estado de la demo del estado del análisis real.
- Limpiar los datos que dependan del video cuando el usuario cambia de archivo.
- Evitar que los widgets se inicialicen con valores contradictorios con el estado guardado.
- Asegurar que acciones como calibrar, cambiar el color, procesar y limpiar tengan una respuesta visual clara.

## Instrucción para integrar en la rama avanzada

1. Revisar primero la arquitectura y las funciones de la rama avanzada.
2. Conservar su funcionalidad, modelos, pipeline, parámetros y capacidades nuevas.
3. Usar esta especificación como guía de presentación y flujo de usuario.
4. Conectar los controles de la interfaz con las funciones existentes en la rama avanzada; no restaurar ni copiar la lógica antigua si ya fue reemplazada.
5. Conservar las capacidades avanzadas aunque no aparezcan en la interfaz de referencia; ubicarlas de forma coherente, por ejemplo, en ajustes avanzados, nuevas pestañas o secciones.
6. Validar que se pueda completar el flujo principal y que errores, progreso y resultados sigan mostrándose correctamente.
