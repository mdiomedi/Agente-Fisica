# Guía práctica de fuerzas y diagrama de cuerpo libre

Esta guía explica cómo usar, configurar y leer las funcionalidades de dinámica agregadas en la rama `feature/implementacion-fuerzas`.

Para la derivación física completa, ver [`FUNCIONALIDADES_FISICAS.md`](FUNCIONALIDADES_FISICAS.md), secciones 3.4 y 4.10.

---

## 1. Dónde están los controles

Ejecutar:

```bash
streamlit run frontend/app.py
```

En la barra lateral aparecen, en este orden:

| Control | Para qué sirve |
| :--- | :--- |
| **Movimiento a analizar** | Elige `circular_horizontal`, `circular_vertical` o `caida_libre`. Determina qué pipeline se ejecuta. |
| **Proporcionar masa conocida** | Activa los campos de masa e incerteza. Si no se activa, las fuerzas se reportan en **N/kg**. |
| **Masa del objeto (kg)** / **Incerteza de la masa (kg)** | Escalan las aceleraciones a newtons y permiten propagar incerteza. |
| **Modelo de contacto** | Define qué fuerza individual se infiere. Las opciones dependen del movimiento. |
| **Coeficiente de fricción μ (supuesto)** | Solo aparece en circulares con modelo `superficie`. |
| **g de referencia (m/s²)** | Valor de comparación local, por defecto `9.80665`. No se ajusta: es una referencia. |
| **Altura mínima del vuelo (m)** | Solo en caída libre; descarta cuadros posteriores al impacto. Default `0.20`. |
| **Escala de vectores de fuerza en el video** | Controla `vector_scale_f`. En `0` las flechas de fuerza desaparecen del video anotado. |

La pestaña **Demo** tiene dos botones: **🧪 Demo circular** y **🧪 Demo caída libre**.

---

## 2. Elegir el modelo de contacto

### Movimiento circular

| Modelo | Cuándo usarlo | Fuerza inferida que se reporta |
| :--- | :--- | :--- |
| `hilo` | El objeto está atado a una cuerda o hilo que solo tracciona. | **Tensión requerida**. |
| `superficie` | Disco, rueda o bloque sobre una superficie con posible fricción. | **Normal de contacto** y **fricción requerida**. Si se carga `μ`, también **fricción máxima** y **margen**. |
| `generico` | No se conoce el mecanismo de restricción. | Solo **restricción requerida**, sin interpretación física adicional. |

### Caída libre

| Modelo | Cuándo usarlo | Fuerza inferida que se reporta |
| :--- | :--- | :--- |
| `aire` | Se quiere estimar el efecto del rozamiento con el aire. | **Arrastre inferido**. |
| `generico` | Caída libre ideal, sin modelo de fluido. | No se reporta arrastre. |

`hilo` y `superficie` **no son válidos** en caída libre. `μ` solo tiene sentido en circulares con `superficie`.

---

## 3. Unidades: N o N/kg

La masa es opcional.

- **Con masa:** el pipeline calcula newtons. Por ejemplo, `f_neta` se expresa en `N`.
- **Sin masa:** el pipeline calcula fuerzas **por unidad de masa**, en `N/kg`. Numéricamente equivalen a aceleraciones, pero se rotulan como N/kg para no inventar newtons.

Regla importante:

> Si no cargaste la masa, ninguna magnitud de `force_metrics` debe mostrarse en `N`.

La excepción es `g_referencia`, que siempre está en `m/s²`.

---

## 4. Qué significa cada métrica de `force_metrics`

Cada entrada tiene esta forma:

```python
{
  "value": 1.5309,
  "uncertainty": 0.0309,
  "unit": "N"
}
```

| Clave | Significado | Cuándo aparece | ¿Inferida? |
| :--- | :--- | :--- | :--- |
| `f_neta` | Resultante desde la aceleración medida. | Siempre | No: viene de la cinemática |
| `f_normal` | Componente normal de la resultante. | Circular | No |
| `f_tangencial` | Componente tangencial de la resultante. | Circular | No |
| `f_peso` | Peso con `g_ref`. | Siempre | No |
| `f_restriccion` | Fuerza de restricción requerida. | Siempre | Según modelo |
| `f_tension` | Tensión requerida. | `hilo` | Sí |
| `f_normal_contacto` | Normal de contacto. | `superficie` | Sí |
| `f_friccion_requerida` | Fricción necesaria para sostener la cinemática observada. | `superficie` | Sí |
| `f_friccion_max` | `μ · N`. | `superficie` con `μ` | Sí |
| `margen_friccion` | `μN − fricción requerida`. Negativo implica que el modelo predice deslizamiento. | `superficie` con `μ` | Sí |
| `f_arrastre` | Arrastre inferido en caída libre. | `caida_libre` con `aire` | Sí |
| `g_referencia` | Gravedad de referencia usada para el peso. | `caida_libre` con `aire` | No |

Las fuerzas individuales se deducen del modelo de contacto. **No son mediciones directas**.

---

## 5. Artefactos que genera el pipeline

| Clave del resultado | Archivo | Contenido |
| :--- | :--- | :--- |
| `force_diagram_path` | PNG | Diagrama de cuerpo libre separado. |
| `dashboard_path` | PNG | Dashboard cinemático con panel de fuerzas. |
| `annotated_video_path` | MP4 | Video anotado con vectores cinemáticos y dinámicos. |
| `force_metrics` | dict | Todas las magnitudes con valor, incerteza y unidad. |
| `force_limitations` | list | Limitaciones del modelo, incluidas en el informe. |
| `force_diagram_vectors` | dict | Vectores usados para dibujar el DCL. Útil para depuración. |
| `kinematic_vectors` | dict | Vectores de posición, velocidad y aceleración de un cuadro representativo, más la base intrínseca cuando corresponde. |
| `df_forces` | DataFrame | Columnas de fuerza cuadro por cuadro. |

En el frontend, el PNG del DCL se descarga con **⬇️ Descargar diagrama de fuerzas (.png)**.

---

## 6. Valores esperados en las demos

### Demo circular

Video sintético con `R = 0.25 m` y `ω = 3.50 rad/s`.

- `ω ≈ 3.500 rad/s`.
- `a_n = ω²R ≈ 3.06 m/s²`.
- Sin masa: `f_neta ≈ 3.06 N/kg`.
- Con `0.5 kg`: `f_neta ≈ 1.53 N`.

### Demo caída libre

Video sintético con `y₀ = 1.60 m` y `g ≈ 9.81 m/s²`.

- `g ≈ 9.77–9.81 m/s²`, según la generación y el filtrado.
- `z_score_g` cercano a 0; se considera compatible si `z ≤ 2`.
- Con `0.2 kg` y modelo `aire`, `f_arrastre` queda cerca de cero. Su signo depende de si `g_exp` cae por encima o por debajo de `g_ref`.

---

## 7. Problemas frecuentes

| Síntoma | Causa probable | Qué hacer |
| :--- | :--- | :--- |
| Aparecen valores en `N/kg` cuando esperabas `N`. | No se activó **Proporcionar masa conocida**. | Cargar masa e incerteza. |
| No aparece `μ`. | El modelo no es `superficie` o el movimiento es caída libre. | Elegir circular con `superficie`. |
| `margen_friccion` negativo. | La fricción máxima predicha es menor que la requerida. | Revisar si el objeto deslizaría; no es un error de código. |
| `f_normal_contacto` negativo. | El modelo de contacto no puede proveer esa dirección de fuerza. | Revisar el modelo elegido; por ejemplo, un hilo no empuja. |
| `f_arrastre` casi cero. | `g_exp ≈ g_ref`. | Es esperable en caída libre sintética o poco disipativa. |
| Las etiquetas del DCL se superponen. | Vectores casi coincidentes, por ejemplo resultante y tensión. | Usar la tabla de fuerzas y el informe, donde los valores están completos. |

---

## 8. Verificación rápida

```bash
python -m unittest discover -s tests -q
```

Los tests específicos de esta funcionalidad son:

- `tests/test_dynamics.py`
- `tests/test_visualizer.py`
- `tests/test_pipeline_forces.py`
- `tests/test_report_contract.py`
- `tests/test_report_generator.py`
