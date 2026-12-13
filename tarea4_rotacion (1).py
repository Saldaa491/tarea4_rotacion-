"""
Tarea 4 - Simulación de sistemas cuantitativos (UNAD, 553318631)
Estudiante: Adrián Saldaña Pacheco
Caso: rotación de empleados (IBM HR Analytics Employee Attrition, 1470 registros).

Uso:  python tarea4_rotacion.py [ruta_del_csv]
Requiere: numpy, pandas, matplotlib, scikit-learn
Salidas: carpeta resultados/ (gráficas PNG, tablas CSV y resultados.txt)
"""
import json
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, RocCurveDisplay)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree

SEMILLA = 42
SALIDA = Path("resultados")
SALIDA.mkdir(exist_ok=True)
BITACORA = []
RES = {}  # cifras clave, se guardan en resultados.json


def escribir(*partes):
    """Muestra en pantalla y guarda en resultados.txt."""
    texto = " ".join(str(p) for p in partes)
    print(texto)
    BITACORA.append(texto)


def guardar(nombre):
    plt.tight_layout()
    plt.savefig(SALIDA / f"{nombre}.png", dpi=160)
    plt.close()


def cargar(ruta):
    """Lee el CSV y revisa calidad."""
    datos = pd.read_csv(ruta, encoding="utf-8-sig")
    assert set(datos["Attrition"]) == {"Yes", "No"}, "Attrition debe contener Yes/No"
    escribir("=== 1. CALIDAD DE LOS DATOS ===")
    escribir(f"Filas: {len(datos)} | Columnas: {datos.shape[1]}")
    escribir(f"Nulos: {int(datos.isna().sum().sum())} | Duplicados: {int(datos.duplicated().sum())}")
    constantes = [c for c in datos if datos[c].nunique() == 1]
    escribir("Columnas constantes eliminadas:", constantes)
    # EmployeeNumber es un identificador: no aporta información predictiva
    return datos.drop(columns=constantes + ["EmployeeNumber"], errors="ignore")


def estadistica_manual(x, nombre):
    """Medidas descriptivas paso a paso, comprobadas con NumPy."""
    x = np.sort(np.asarray(x, dtype=float))
    n, suma = len(x), x.sum()
    media = suma / n
    mediana = x[n // 2] if n % 2 else (x[n // 2 - 1] + x[n // 2]) / 2
    sc = ((x - media) ** 2).sum()
    var = sc / (n - 1)
    desv = var ** 0.5
    q1, q3 = np.percentile(x, [25, 75])
    ric = q3 - q1
    inf, sup = q1 - 1.5 * ric, q3 + 1.5 * ric
    escribir(f"\n--- {nombre} (n = {n}) ---")
    escribir(f"Media = suma/n = {suma:.0f}/{n} = {media:.4f}")
    escribir(f"Mediana (datos ordenados) = {mediana:.2f}")
    escribir(f"Varianza = suma(x-media)^2/(n-1) = {sc:.2f}/{n-1} = {var:.4f}")
    escribir(f"Desviación = raíz({var:.4f}) = {desv:.4f}")
    escribir(f"CV = desviación/media = {desv:.4f}/{media:.4f} = {desv/media:.4f}")
    escribir(f"Q1 = {q1:.2f}; Q3 = {q3:.2f}; RIC = {q3:.2f}-{q1:.2f} = {ric:.2f}")
    escribir(f"Límites: [{inf:.2f}, {sup:.2f}]; atípicos = {int(((x < inf) | (x > sup)).sum())}")
    RES.setdefault("desc", {})[nombre] = dict(n=n, suma=suma, media=media, mediana=mediana, sc=sc, var=var,
        desv=desv, cv=desv / media, q1=q1, q3=q3, ric=ric, inf=inf, sup=sup,
        atip=int(((x < inf) | (x > sup)).sum()), moda=float(pd.Series(x).mode()[0]))
    assert np.isclose(media, np.mean(x)) and np.isclose(var, np.var(x, ddof=1))
    escribir("Comprobación con NumPy: coincide")


def probabilidades(d):
    """Probabilidad total, Bayes y distribución binomial."""
    escribir("\n=== 3. PROBABILIDAD ===")
    n = len(d)
    r, h = d.Attrition.eq("Yes"), d.OverTime.eq("Yes")
    p_r, p_h, p_rh = r.mean(), h.mean(), (r & h).mean()
    RES["prob"] = dict(n=n, r=int(r.sum()), h=int(h.sum()), rh=int((r & h).sum()))
    escribir(f"P(retiro) = {r.sum()}/{n} = {p_r:.4f}")
    escribir(f"P(horas extra) = {h.sum()}/{n} = {p_h:.4f}")
    escribir(f"P(retiro y horas extra) = {(r & h).sum()}/{n} = {p_rh:.4f}")
    escribir(f"P(retiro | horas extra) = {p_rh:.4f}/{p_h:.4f} = {p_rh/p_h:.4f}")
    p_h_r = p_rh / p_r
    escribir(f"Bayes: P(H|R)P(R)/P(H) = {p_h_r:.4f}*{p_r:.4f}/{p_h:.4f} = {p_h_r*p_r/p_h:.4f}")
    # Binomial: retiros en un equipo de 20, suponiendo independencia
    m = 20
    pmf = [comb(m, k) * p_r ** k * (1 - p_r) ** (m - k) for k in range(m + 1)]
    escribir(f"Binomial(20, {p_r:.4f}): E = n*p = {m*p_r:.4f}; Var = n*p*(1-p) = {m*p_r*(1-p_r):.4f}")
    escribir(f"P(X=0) = {pmf[0]:.4f}; P(X>=5) = {sum(pmf[5:]):.4f}")
    RES["prob"].update(pmf0=pmf[0], p5=sum(pmf[5:]), pmf3=pmf[3])
    plt.bar(range(m + 1), pmf)
    plt.xlabel("Retiros en un equipo de 20"); plt.ylabel("Probabilidad")
    plt.title("Distribución binomial de retiros"); guardar("05_binomial")


def exploracion(d):
    """Gráficas del análisis exploratorio."""
    escribir("\n=== 4. ANÁLISIS EXPLORATORIO ===")
    conteo = d.Attrition.value_counts()
    barras = plt.bar(["Permanece", "Se retira"], [conteo["No"], conteo["Yes"]])
    plt.bar_label(barras); plt.ylabel("Empleados"); plt.title("Distribución de la rotación")
    guardar("01_clases")

    num = ["Age", "MonthlyIncome", "YearsAtCompany"]
    etiquetas = ["Edad (años)", "Ingreso mensual", "Años en la empresa"]
    fig, ejes = plt.subplots(2, 3, figsize=(12, 6))
    for j, (c, t) in enumerate(zip(num, etiquetas)):
        ejes[0, j].hist(d[c], bins=25); ejes[0, j].set_title(t)
        ejes[1, j].boxplot([d.loc[d.Attrition == v, c] for v in ["No", "Yes"]])
        ejes[1, j].set_xticklabels(["Permanece", "Se retira"])
    guardar("02_distribuciones")

    for i, c in enumerate(["OverTime", "Department", "JobRole", "MaritalStatus"]):
        t = d.groupby(c).Attrition.agg(n="size", retiros=lambda s: s.eq("Yes").sum())
        t["tasa_%"] = (100 * t.retiros / t.n).round(2)
        RES.setdefault("tasas", {})[c] = [(i, int(f.n), int(f.retiros), float(f["tasa_%"])) for i, f in t.iterrows()]
        t.to_csv(SALIDA / f"tasa_{c}.csv")
        escribir(f"\nTasa de retiro por {c}:\n{t.to_string()}")
        t["tasa_%"].sort_values().plot.barh(figsize=(8, 4))
        plt.xlabel("Tasa de retiro (%)"); guardar(f"03_{i+1}_{c}")

    cols = ["Age", "MonthlyIncome", "TotalWorkingYears", "YearsAtCompany", "DistanceFromHome", "JobLevel"]
    corr = d[cols].corr()
    corr.round(4).to_csv(SALIDA / "correlaciones.csv")
    plt.figure(figsize=(7, 6)); plt.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r"); plt.colorbar()
    plt.xticks(range(len(cols)), cols, rotation=90); plt.yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            plt.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    guardar("04_correlacion")
    x, y = d.Age, d.MonthlyIncome
    sxy = ((x - x.mean()) * (y - y.mean())).sum()
    sxx, syy = ((x - x.mean()) ** 2).sum(), ((y - y.mean()) ** 2).sum()
    RES["pearson"] = dict(sxy=sxy, sxx=sxx, syy=syy, r=sxy / np.sqrt(sxx * syy))
    escribir(f"\nPearson edad-ingreso: r = Sxy/raíz(Sxx*Syy) = {sxy:.2f}/raíz({sxx:.2f}*{syy:.2f})"
             f" = {sxy/np.sqrt(sxx*syy):.4f}")


def ejercicios_a_mano(e):
    """Ejercicios paso a paso con los primeros 10 empleados del entrenamiento."""
    escribir("\n=== 3b. EJERCICIOS MANUALES (10 empleados) ===")
    m = e.head(10)
    x = m.TotalWorkingYears.to_numpy(float)
    y = m.MonthlyIncome.to_numpy(float)
    dx, dy = x - x.mean(), y - y.mean()
    sxx, syy, sxy = (dx ** 2).sum(), (dy ** 2).sum(), (dx * dy).sum()
    b1 = sxy / sxx
    b0 = y.mean() - b1 * x.mean()
    r = sxy / np.sqrt(sxx * syy)
    sse = ((y - (b0 + b1 * x)) ** 2).sum()
    assert np.allclose([b1, b0], np.polyfit(x, y, 1)) and np.isclose(r, np.corrcoef(x, y)[0, 1])
    RES["mano"] = dict(x=x.tolist(), y=y.tolist(), mx=x.mean(), my=y.mean(), sxx=sxx, syy=syy,
                       sxy=sxy, b1=b1, b0=b0, r=r, sse=sse, r2=1 - sse / syy)
    escribir(f"b1 = Sxy/Sxx = {b1:.4f}; b0 = {b0:.4f}; r = {r:.4f}; R2 = {1 - sse/syy:.4f}")


def gini(y):
    p = np.mean(y)
    return 1 - p ** 2 - (1 - p) ** 2


def explicar_modelos(modelos, Xe, ye, Xp, yp):
    """Reconstruye a mano la raíz del árbol y una probabilidad logística."""
    escribir("\n=== 5b. CÓMO DECIDEN LOS MODELOS ===")
    arbol = modelos["Árbol de decisión"]
    t = arbol.named_steps["modelo"].tree_
    nombres = arbol.named_steps["prep"].get_feature_names_out()
    Z = arbol.named_steps["prep"].transform(Xe)
    Z = Z.toarray() if hasattr(Z, "toarray") else Z
    j, corte = t.feature[0], t.threshold[0]
    izq = Z[:, j] <= corte
    pesos = len(ye) / (2 * np.bincount(ye))  # class_weight="balanced"
    w = pesos[ye.to_numpy()]
    nodos = []
    for mascara in (np.ones(len(ye), bool), izq, ~izq):
        yy, ww = ye.to_numpy()[mascara], w[mascara]
        p = ww[yy == 1].sum() / ww.sum()
        nodos.append(dict(n=int(mascara.sum()), si=int(yy.sum()), no=int((yy == 0).sum()),
                          p=p, gini=1 - p ** 2 - (1 - p) ** 2, peso=ww.sum()))
    raiz, a, b = nodos
    ganancia = raiz["gini"] - (a["peso"] * a["gini"] + b["peso"] * b["gini"]) / raiz["peso"]
    assert np.isclose(raiz["gini"], t.impurity[0])
    var = nombres[j].split("__")[1]
    real = corte
    if nombres[j].startswith("num__"):
        esc = arbol.named_steps["prep"].named_transformers_["num"]
        k = list(esc.feature_names_in_).index(var)
        real = corte * esc.scale_[k] + esc.mean_[k]
    RES["raiz"] = dict(var=var, corte=float(real), pesos=pesos.tolist(), nodos=nodos, ganancia=ganancia)
    escribir(f"Raíz: {var} <= {real:.2f}; Gini {raiz['gini']:.4f}; reducción {ganancia:.4f}")

    lr = modelos["Regresión logística"]
    zz = lr.named_steps["prep"].transform(Xp.iloc[[0]])
    zz = (zz.toarray() if hasattr(zz, "toarray") else zz)[0]
    mod = lr.named_steps["modelo"]
    aportes = pd.Series(mod.coef_[0] * zz, index=lr.named_steps["prep"].get_feature_names_out())
    z = mod.intercept_[0] + aportes.sum()
    p = 1 / (1 + np.exp(-z))
    assert np.isclose(p, lr.predict_proba(Xp.iloc[[0]])[0, 1])
    top = aportes.reindex(aportes.abs().sort_values(ascending=False).index).head(6)
    RES["logistica"] = dict(b0=float(mod.intercept_[0]), top=[(k.split("__")[1], float(v)) for k, v in top.items()],
                            resto=float(aportes.sum() - top.sum()), z=float(z), p=float(p), real=int(yp.iloc[0]))
    escribir(f"Logística, empleado 1 de prueba: z = {z:.4f}; p = 1/(1+e^-z) = {p:.4f}")

    # Recorrido de dos empleados de prueba por las preguntas del árbol
    Zp = arbol.named_steps["prep"].transform(Xp)
    Zp = Zp.toarray() if hasattr(Zp, "toarray") else Zp
    esc = arbol.named_steps["prep"].named_transformers_["num"]
    RES["recorridos"] = []
    for real in (1, 0):
        i = int(np.flatnonzero(yp.to_numpy() == real)[0])
        nodo, pasos = 0, []
        while t.children_left[nodo] != -1:
            f, u = t.feature[nodo], t.threshold[nodo]
            v = nombres[f].split("__")[1]
            valor = Zp[i, f]
            if nombres[f].startswith("num__"):
                k = list(esc.feature_names_in_).index(v)
                u_o, valor_o = u * esc.scale_[k] + esc.mean_[k], Xp.iloc[i][v]
            else:
                u_o, valor_o = u, valor
            menor = bool(Zp[i, f] <= u)
            pasos.append((v, float(valor_o), float(u_o), menor))
            nodo = t.children_left[nodo] if menor else t.children_right[nodo]
        prob = float(arbol.predict_proba(Xp.iloc[[i]])[0, 1])
        RES["recorridos"].append(dict(real=real, pasos=pasos, p=prob))
        escribir(f"Recorrido (real={real}): {pasos} -> puntaje {prob:.4f}")

    # Perfiles hipotéticos: se parte del empleado "típico" del entrenamiento
    base = {c: (Xe[c].median() if pd.api.types.is_numeric_dtype(Xe[c]) else Xe[c].mode()[0]) for c in Xe}
    A = dict(base, OverTime="Yes", MonthlyIncome=2500, Age=25, YearsAtCompany=1, TotalWorkingYears=3,
             YearsInCurrentRole=0, YearsWithCurrManager=0, YearsSinceLastPromotion=0, JobLevel=1,
             MaritalStatus="Single", StockOptionLevel=0)
    B = dict(base, OverTime="No", MonthlyIncome=10000, Age=42, YearsAtCompany=10, TotalWorkingYears=18,
             YearsInCurrentRole=7, YearsWithCurrManager=7, JobLevel=3, MaritalStatus="Married",
             StockOptionLevel=1)
    nuevos = pd.DataFrame([A, B])[Xe.columns]
    RES["perfiles"] = {n: m.predict_proba(nuevos)[:, 1].tolist() for n, m in modelos.items()}
    escribir("Puntajes de riesgo perfiles A y B:", {k: np.round(v, 4).tolist() for k, v in RES["perfiles"].items()})


def modelar(d):
    """Divide, entrena, valida y evalúa tres modelos."""
    escribir("\n=== 5. MODELADO PREDICTIVO ===")
    X = d.drop(columns="Attrition")
    y = d.Attrition.map({"No": 0, "Yes": 1})
    Xe, Xp, ye, yp = train_test_split(X, y, test_size=0.20, random_state=SEMILLA, stratify=y)
    escribir(f"Entrenamiento: {len(Xe)} (retiros {ye.sum()}) | Prueba: {len(Xp)} (retiros {yp.sum()})")

    categ = X.select_dtypes(exclude="number").columns.tolist()
    numer = [c for c in X if c not in categ]
    prep = ColumnTransformer([("num", StandardScaler(), numer),
                              ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categ)])
    estimadores = {
        "Árbol de decisión": DecisionTreeClassifier(max_depth=3, min_samples_leaf=20,
                                                    class_weight="balanced", random_state=SEMILLA),
        "Regresión logística": LogisticRegression(max_iter=3000, class_weight="balanced"),
        "Bosque aleatorio": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                   class_weight="balanced", random_state=SEMILLA),
    }
    modelos = {k: Pipeline([("prep", prep), ("modelo", v)]) for k, v in estimadores.items()}

    # La elección se hace con validación cruzada, sin mirar la prueba
    cv = StratifiedKFold(5, shuffle=True, random_state=SEMILLA)
    f1cv = {}
    for nombre, m in modelos.items():
        s = cross_val_score(m, Xe, ye, cv=cv, scoring="f1")
        f1cv[nombre] = s.mean()
        escribir(f"{nombre}: F1 validación = {s.mean():.4f} +/- {s.std():.4f}; pliegues = {s.round(4)}")
    elegido = max(f1cv, key=f1cv.get)
    RES.update(elegido=elegido, n_e=len(Xe), n_p=len(Xp), si_e=int(ye.sum()), si_p=int(yp.sum()),
               cv={k: cross_val_score(m, Xe, ye, cv=cv, scoring="f1").tolist() for k, m in modelos.items()},
               categoricas=categ, numericas=numer, matrices={}, metricas={})
    escribir("Modelo elegido por validación:", elegido)

    filas, preds = [], {}
    for nombre, m in modelos.items():
        m.fit(Xe, ye)
        p = preds[nombre] = m.predict(Xp)
        prob = m.predict_proba(Xp)[:, 1]
        vn, fp, fn, vp = confusion_matrix(yp, p).ravel()
        escribir(f"\n--- {nombre} en prueba ---\nVN={vn} FP={fp} FN={fn} VP={vp}")
        ex, pr, se = (vp + vn) / len(yp), vp / (vp + fp), vp / (vp + fn)
        f1 = 2 * pr * se / (pr + se)
        escribir(f"Exactitud = ({vp}+{vn})/{len(yp)} = {ex:.4f}")
        escribir(f"Precisión = {vp}/({vp}+{fp}) = {pr:.4f}")
        escribir(f"Sensibilidad = {vp}/({vp}+{fn}) = {se:.4f}")
        escribir(f"F1 = 2*{pr:.4f}*{se:.4f}/({pr:.4f}+{se:.4f}) = {f1:.4f}")
        RES["matrices"][nombre] = [int(vn), int(fp), int(fn), int(vp)]
        RES["metricas"][nombre] = [ex, pr, se, f1, float(roc_auc_score(yp, prob))]
        assert np.allclose([ex, pr, se, f1], [accuracy_score(yp, p), precision_score(yp, p),
                                              recall_score(yp, p), f1_score(yp, p)])
        filas.append([nombre, ex, pr, se, f1, roc_auc_score(yp, prob), f1cv[nombre]])
        ConfusionMatrixDisplay.from_predictions(yp, p, display_labels=["Permanece", "Se retira"])
        plt.title(nombre); plt.xlabel("Predicción"); plt.ylabel("Valor real"); guardar(f"06_matriz_{nombre.split()[0]}")
    base = 1 - yp.mean()
    escribir(f"\nReferencia 'todos permanecen': exactitud = {(yp == 0).sum()}/{len(yp)} = {base:.4f}")
    tabla = pd.DataFrame(filas, columns=["modelo", "exactitud", "precision", "sensibilidad",
                                         "F1", "AUC", "F1_validacion"]).set_index("modelo")
    tabla.round(4).to_csv(SALIDA / "metricas.csv")
    escribir("\n" + tabla.round(4).to_string())

    ax = plt.gca()
    for nombre, m in modelos.items():
        RocCurveDisplay.from_estimator(m, Xp, yp, ax=ax, name=nombre)
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("Tasa de falsos positivos"); ax.set_ylabel("Sensibilidad"); guardar("07_roc")

    arbol = modelos["Árbol de decisión"]
    nombres = arbol.named_steps["prep"].get_feature_names_out()
    plt.figure(figsize=(18, 8))
    plot_tree(arbol.named_steps["modelo"], feature_names=[n.split("__")[1] for n in nombres],
              class_names=["Permanece", "Se retira"], filled=True, fontsize=8)
    guardar("08_arbol")

    imp = pd.Series(modelos["Bosque aleatorio"].named_steps["modelo"].feature_importances_,
                    index=[n.split("__")[1] for n in nombres]).sort_values().tail(10)
    imp.plot.barh(figsize=(8, 5)); plt.title("10 variables más importantes (bosque)"); guardar("09_importancia")
    RES["importancia"] = [(k, float(v)) for k, v in imp.items()][::-1]
    explicar_modelos(modelos, Xe, ye, Xp, yp)
    return yp.to_numpy(), preds[elegido], modelos[elegido], Xp, elegido


def simular(yp, pred, modelo, Xp, elegido, repeticiones=10000):
    """Simulación bajo incertidumbre: bootstrap y Monte Carlo."""
    escribir("\n=== 6. SIMULACIÓN ===")
    rng = np.random.default_rng(SEMILLA)
    sens = []
    for _ in range(repeticiones):
        i = rng.integers(0, len(yp), len(yp))
        if yp[i].sum():
            sens.append(pred[i][yp[i] == 1].mean())
    a, b = np.percentile(sens, [2.5, 97.5])
    RES["boot"] = [float(a), float(b)]
    escribir(f"Bootstrap ({repeticiones}) sensibilidad de {elegido}: IC95% = [{a:.4f}, {b:.4f}]")
    # Con pesos balanceados las probabilidades quedan infladas: son puntajes de riesgo.
    # Para contar retiros se usa la tasa observada en la prueba.
    tasa = yp.mean()
    retiros = rng.binomial(len(yp), tasa, repeticiones)
    q = np.percentile(retiros, [2.5, 50, 97.5])
    RES["mc"] = dict(p=float(tasa), media=float(retiros.mean()), q=q.tolist())
    escribir(f"Monte Carlo de retiros en {len(yp)} empleados (p = {tasa:.4f}): "
             f"media = {retiros.mean():.2f}; percentiles 2.5/50/97.5 = {q}")
    plt.hist(retiros, bins=30); plt.xlabel("Retiros simulados"); plt.ylabel("Frecuencia")
    plt.title("Simulación Monte Carlo"); guardar("10_montecarlo")


def main():
    matplotlib.use("Agg")
    ruta = Path(sys.argv[1] if len(sys.argv) > 1 else "WA_Fn-UseC_-HR-Employee-Attrition.csv")
    if not ruta.is_file():
        sys.exit(f"No se encontró {ruta}. Coloque el CSV de Kaggle junto a este archivo.")
    d = cargar(ruta)
    # El análisis exploratorio usa solo el 80 % de entrenamiento (misma partición del modelado)
    e, _ = train_test_split(d, test_size=0.20, random_state=SEMILLA, stratify=d.Attrition)
    escribir("\n=== 2. ESTADÍSTICA DESCRIPTIVA ===")
    for c in ["Age", "MonthlyIncome", "YearsAtCompany"]:
        estadistica_manual(e[c], c)
    probabilidades(e)
    ejercicios_a_mano(e)
    exploracion(e)
    simular(*modelar(d))
    (SALIDA / "resultados.json").write_text(json.dumps(RES, default=float, ensure_ascii=False), encoding="utf-8")
    (SALIDA / "resultados.txt").write_text("\n".join(BITACORA), encoding="utf-8")


if __name__ == "__main__":
    main()
