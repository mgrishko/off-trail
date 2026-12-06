---
trigger: glob
globs: "router/**/*.py, app/**/*.py, tests/**/*.py, config/cost_config.yaml"
description: "Правила ядра маршрутизации Numba A*, модели стоимости, supercover-сглаживания, верификации Дейкстрой и FastAPI-сервиса."
---

# Правила движка маршрутизации (SPEC v3)

## 1. Разделение данных и весов
* `data/artifacts/layers_vN.npz` хранит **только примитивы** (`dem`, `slope_max`, `p_zherep`, `unc_ens`, `clear_obs`, `esa_frac[k]`, маски `trail`, `road`, `water`, `major_river`, `lake`, `cliff`, `protected`, `subalpine`, `component_id`, `affine`, `crs`).
* Веса проходимости и штрафы задаются в `config/cost_config.yaml` (монтируется `:ro` в Docker Compose) и применяются векторизованно при старте сервиса (~10 мс) для построения матрицы сопротивления $\eta(v)$ и 8 направленных массивов стоимости ребра (`float32`).

## 2. Функция стоимости и допустимость A*
* **Базовая стоимость ребра ($u \to v$):**
  $$\eta_{\text{ML}}(v) = (1 - P_{\text{zherep}}(v)) \cdot w_{\text{ESA}}(v) + P_{\text{zherep}}(v) \cdot w_{\text{zherep}}$$
  $$c(u \to v) = \frac{\eta_{uv} \cdot \ell_{uv}}{v_T(S_{uv})} + p_{\text{water}}(v), \quad \eta_{uv} = \frac{\eta_u + \eta_v}{2}$$
  где $\ell_{uv} \in \{30, 30\sqrt{2}\}\text{ м}$, $S_{uv} = (h_v - h_u)/\ell_{uv}$, $v_T(S) = 6 \cdot e^{-3.5|S + 0.05|}\text{ км/ч}$ (в расчетах приводить к единым единицам СИ: метры, секунды, м/с).
* **Энтропийный риск (офлайн, Эксперимент №3):** считается через `logaddexp` по откалиброванной вероятности Бернулли $p = P_{\text{zherep}}$ (НЕ по `unc_ens`):
  $$c_v^\theta = \frac{1}{\theta} \ln\Big[(1 - p)\,e^{\theta t_v w_{\text{ESA}}} + p\,e^{\theta t_v w_{\text{zherep}}}\Big], \quad t_v = \ell_{uv}/v_T(S_{uv})$$
* **Приоритет троп и дорог OSM:** ячейки `trail` и `road` перекрывают ML/ESA, штраф воды и барьер `slope_max > 35°`, получая $\eta_{\min} = 1.0$.
* **Нормировка:** `trail = 1.0` ($\eta_{\min} = 1.0$), открытый луг вне тропы `~1.5–1.67` (множитель Тоблера $\times 0.6$), `w_zherep` в `[10, 30]`. Любая ячейка обязана иметь $\eta \ge \eta_{\min} = 1.0$ и $p_{\text{water}} \ge 0$.

## 3. Барьеры, топология 8-графа и сглаживание
* **Жесткие барьеры ($\infty$):** `cliff` (`all_touched=True`), стоячие озёра `lake` (`natural=water`, `water != 'river'`) и `slope_max > 35°` вне троп/дорог OSM.
* **Реки и ручьи (`water` и `esa_frac_80`):** легко проходимы в летнюю межень с умеренным конечным штрафом $p_{\text{water}}(v) > 0$ и весом `esa_weights[80]` из `config/cost_config.yaml` (никогда не `inf`). Крупные реки (`major_river`) и ООПТ (`protected`) — только флаги предупреждений в UI.
* **Запрет диагональных утечек:** диагональный шаг $u \to v$ разрешен только если обе ортогональные смежные ячейки проходимы ($\ne \infty$).
* **Связность:** предрасчитанные `component_id` (`scipy.ndimage.label`) обеспечивают ответ «нет пути» за $O(1)$ и привязку A/B к ближайшей проходимой ячейке той же компоненты.
* **Поиск пути:** `Numba @njit(nogil=True, cache=True)` с собственной бинарной кучей на предвыделенных массивах (`g` в `float64`, рёбра в `float32`) и допустимой консистентной эвристикой $h(n) = d_{\text{euclid}}(n, \text{goal}) \cdot \eta_{\min} / V_{\max}$ ($V_{\max} = 6.0\text{ км/ч} = 1.6666667\text{ м/с}$).
* **Верификация и тесты:** 100% совпадение стоимости с `scipy.sparse.csgraph.dijkstra` (`rel_err <= 1e-6`) на 1000 случайных пар + property-тесты на отсутствие $\infty$-ячеек.
* **Сглаживание:** Дуглас–Пейкер + проверка каждого отрезка обходом **supercover (Amanatides–Woo)**; упрощение принимается только при отсутствии $\infty$-ячеек и росте реальной стоимости $\le 1\text{--}2\%$; итоговое время пересчитывается по сглаженной геометрии.

## 4. FastAPI-сервис (`app/`)
* 1 процесс FastAPI + threadpool (общие матрицы в RAM, прогрев Numba JIT при старте).
* `POST /route`: A/B и режим (`esa` / `ml`) $\to$ GeoJSON, профиль высот, диапазон времени, `data_version` и флаги сегментов (доля вне троп, `unc_ens`, `clear_obs`, уклон $> 25^\circ$, переходы рек, `major_river`, `protected`).
* `POST /gpx`: stateless-экспорт GPX (`gpxpy`) из переданной геометрии.
