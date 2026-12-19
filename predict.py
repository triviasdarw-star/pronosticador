"""Pronosticador Premier League.

Descarga resultados de football-data.co.uk, entrena un modelo de goles (Poisson),
lo compara con las cuotas reales de The Odds API y guarda data/results.json.
"""
import difflib
import io
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
from scipy.sparse import csr_matrix, hstack
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import OneHotEncoder

KEY = os.environ.get("ODDS_API_KEY", "").strip()
SALIDA = os.path.join("data", "results.json")
MIN_PARTIDOS = 40  # menos partidos que esto = equipo con pocos datos

ALIAS = {
    "Manchester United": "Man United", "Manchester City": "Man City",
    "Tottenham Hotspur": "Tottenham", "Newcastle United": "Newcastle",
    "Nottingham Forest": "Nott'm Forest", "Wolverhampton Wanderers": "Wolves",
    "Brighton and Hove Albion": "Brighton", "West Ham United": "West Ham",
    "Leicester City": "Leicester", "Leeds United": "Leeds", "AFC Bournemouth": "Bournemouth",
    "Ipswich Town": "Ipswich", "Norwich City": "Norwich", "Luton Town": "Luton",
    "Sunderland AFC": "Sunderland", "Sheffield United": "Sheffield United",
    "Hull City": "Hull", "Coventry City": "Coventry",
}


def codigos_temporada(n=5):
    hoy = datetime.now(timezone.utc)
    ini = hoy.year if hoy.month >= 8 else hoy.year - 1
    return [f"{a % 100:02d}{(a + 1) % 100:02d}" for a in range(ini - n + 1, ini + 1)]


def descargar(t):
    url = f"https://www.football-data.co.uk/mmz4281/{t}/E0.csv"
    ultimo = None
    for _ in range(3):
        try:
            r = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            d = pd.read_csv(io.BytesIO(r.content), encoding="latin-1")
            d["Temporada"] = t
            d["Date"] = pd.to_datetime(d["Date"], dayfirst=True, format="mixed", errors="coerce")
            print(f"Cargada {t}: {len(d)} filas")
            return d
        except Exception as e:  # noqa: BLE001
            ultimo = e
    print(f"No se pudo cargar {t}: {ultimo}")
    return None


def cargar_datos():
    partes = [d for d in (descargar(t) for t in codigos_temporada()) if d is not None]
    if not partes:
        sys.exit("No se pudo descargar ningún dato de football-data.co.uk")
    df = pd.concat(partes, ignore_index=True)
    df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]).copy()
    return df.sort_values("Date").reset_index(drop=True)


def entrenar(datos, fecha_ref, vida_media=365):
    n = len(datos)
    filas = pd.DataFrame({
        "eq": list(datos.HomeTeam) + list(datos.AwayTeam),
        "rival": list(datos.AwayTeam) + list(datos.HomeTeam),
        "local": [1] * n + [0] * n,
        "goles": list(datos.FTHG) + list(datos.FTAG),
        "fecha": list(datos.Date) * 2,
    })
    dias = (fecha_ref - filas["fecha"]).dt.days.clip(lower=0)
    pesos = 0.5 ** (dias / vida_media)
    enc = OneHotEncoder(handle_unknown="ignore")
    X = hstack([enc.fit_transform(filas[["eq", "rival"]]), csr_matrix(filas[["local"]].values)]).tocsr()
    modelo = PoissonRegressor(alpha=0.002, max_iter=2000)
    modelo.fit(X, filas["goles"], sample_weight=pesos)
    return modelo, enc, set(datos.HomeTeam) | set(datos.AwayTeam)


def goles_esperados(modelo, enc, local, visita):
    filas = pd.DataFrame({"eq": [local, visita], "rival": [visita, local], "local": [1, 0]})
    X = hstack([enc.transform(filas[["eq", "rival"]]), csr_matrix(filas[["local"]].values)]).tocsr()
    lh, la = modelo.predict(X)
    return lh, la


def probabilidades(lh, la, n=10):
    g = np.arange(n + 1)
    M = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
    M = M / M.sum()
    return (np.tril(M, -1).sum(), np.trace(M), np.triu(M, 1).sum(), M[np.add.outer(g, g) >= 3].sum())


def prueba_historica(df):
    cols = next((c for c in (["AvgH", "AvgD", "AvgA"], ["B365H", "B365D", "B365A"])
                 if all(x in df.columns for x in c)), None)
    if cols is None:
        return None
    actual = df.loc[df.Date.idxmax(), "Temporada"]
    test = df[df.Temporada == actual].copy()
    test["mes"] = test.Date.dt.to_period("M")
    pm_l, pk_l, real_l = [], [], []
    for _, grupo in test.groupby("mes"):
        ini = grupo.Date.min()
        previo = df[df.Date < ini]
        if len(previo) < 300:
            continue
        m, enc, conocidos = entrenar(previo, ini)
        for r in grupo.itertuples(index=False):
            cuotas = [getattr(r, c) for c in cols]
            if r.HomeTeam not in conocidos or r.AwayTeam not in conocidos or any(pd.isna(cuotas)):
                continue
            lh, la = goles_esperados(m, enc, r.HomeTeam, r.AwayTeam)
            pm_l.append(np.array(probabilidades(lh, la)[:3]))
            pk = 1 / np.array(cuotas, dtype=float)
            pk_l.append(pk / pk.sum())
            real_l.append(0 if r.FTHG > r.FTAG else (1 if r.FTHG == r.FTAG else 2))
    if len(real_l) < 10:
        return None
    PM, PK, real = np.array(pm_l), np.array(pk_l), np.array(real_l)
    idx = np.arange(len(real))
    return {
        "temporada": actual,
        "partidos": int(len(real)),
        "acierto_modelo": float((PM.argmax(1) == real).mean()),
        "acierto_mercado": float((PK.argmax(1) == real).mean()),
        "ll_modelo": float(-np.log(PM[idx, real]).mean()),
        "ll_mercado": float(-np.log(PK[idx, real]).mean()),
    }


def a_football_data(nombre, conocidos):
    n = ALIAS.get(nombre, nombre)
    if n in conocidos:
        return n
    cand = difflib.get_close_matches(n, list(conocidos), n=1, cutoff=0.6)
    return cand[0] if cand else None


def pedir_cuotas():
    r = requests.get(
        "https://api.the-odds-api.com/v4/sports/soccer_epl/odds",
        params={"apiKey": KEY, "regions": "uk", "markets": "h2h,totals", "oddsFormat": "decimal"},
        timeout=30,
    )
    if r.status_code != 200:
        try:
            msg = r.json().get("message")
        except Exception:  # noqa: BLE001
            msg = r.text[:200]
        sys.exit(f"The Odds API respondió {r.status_code}: {msg}")
    return r.json(), r.headers.get("x-requests-remaining")


def procesar_evento(e, modelo, enc, conocidos, conteo, ahora):
    hora = pd.to_datetime(e["commence_time"], utc=True)
    if hora <= ahora:
        return None
    local = a_football_data(e["home_team"], conocidos)
    visita = a_football_data(e["away_team"], conocidos)
    if not local or not visita:
        print("Sin datos para:", e["home_team"], "vs", e["away_team"])
        return None

    mejor, prom = {}, {"L": [], "E": [], "V": []}
    for b in e["bookmakers"]:
        for mk in b["markets"]:
            for o in mk["outcomes"]:
                if mk["key"] == "h2h":
                    k = "L" if o["name"] == e["home_team"] else ("V" if o["name"] == e["away_team"] else "E")
                elif mk["key"] == "totals" and o["name"] == "Over" and o.get("point") == 2.5:
                    k = "O25"
                else:
                    continue
                if k in prom:
                    prom[k].append(o["price"])
                if o["price"] > mejor.get(k, (0, ""))[0]:
                    mejor[k] = (o["price"], b["title"])
    if not all(prom[k] for k in "LEV"):
        return None

    lh, la = goles_esperados(modelo, enc, local, visita)
    pL, pE, pV, pO = probabilidades(lh, la)
    modelo_p = {"L": pL, "E": pE, "V": pV, "O25": pO}
    imp = np.array([1 / np.mean(prom[k]) for k in "LEV"])
    imp = imp / imp.sum()
    mercado = dict(zip("LEV", imp))
    ev = {k: modelo_p[k] * mejor[k][0] - 1 for k in modelo_p if k in mejor}
    ev_lev = max(ev[k] for k in "LEV")
    dif = max(abs(modelo_p[k] - mercado[k]) for k in "LEV")

    n_local, n_visita = int(conteo.get(local, 0)), int(conteo.get(visita, 0))
    avisos = []
    for nombre, n in ((e["home_team"], n_local), (e["away_team"], n_visita)):
        if n < MIN_PARTIDOS:
            avisos.append(f"Pocos datos de {nombre} ({n} partidos en el historial). "
                          "Los equipos recién ascendidos suelen estar mal estimados.")
    if ev_lev > 0.25:
        avisos.append("Un valor esperado tan alto casi siempre indica un error del modelo, "
                      "no una oportunidad real.")
    if dif > 0.15:
        avisos.append("El modelo difiere más de 15 puntos del mercado. El mercado suele saber cosas "
                      "que el modelo no (lesiones, alineaciones, sanciones).")

    return {
        "local": e["home_team"], "visita": e["away_team"], "inicio": hora.isoformat(),
        "modelo": {k: round(float(v), 4) for k, v in modelo_p.items()},
        "mercado": {k: round(float(v), 4) for k, v in mercado.items()},
        "cuotas": {k: [round(float(v[0]), 2), v[1]] for k, v in mejor.items()},
        "ev": {k: round(float(v), 4) for k, v in ev.items()},
        "partidos_datos": {"local": n_local, "visita": n_visita},
        "ev_sospechoso": bool(ev_lev > 0.25),
        "avisos": avisos,
    }


def main():
    if not KEY:
        sys.exit("Falta la clave: crea el secreto ODDS_API_KEY en GitHub (Settings > Secrets).")
    df = cargar_datos()
    metricas = prueba_historica(df)
    if metricas:
        print("Prueba histórica:", json.dumps(metricas))

    ahora = pd.Timestamp.now(tz="UTC")
    modelo, enc, conocidos = entrenar(df, ahora.tz_localize(None))
    conteo = pd.concat([df.HomeTeam, df.AwayTeam]).value_counts()

    eventos, restantes = pedir_cuotas()
    partidos = []
    for e in sorted(eventos, key=lambda x: x["commence_time"]):
        p = procesar_evento(e, modelo, enc, conocidos, conteo, ahora)
        if p:
            partidos.append(p)

    os.makedirs(os.path.dirname(SALIDA), exist_ok=True)
    salida = {
        "generado": ahora.isoformat(),
        "liga": "Premier League",
        "creditos_restantes": restantes,
        "metricas": metricas,
        "partidos": partidos,
    }
    with open(SALIDA, "w", encoding="utf-8") as f:
        json.dump(salida, f, ensure_ascii=False, indent=1)
    print(f"Guardado {SALIDA} con {len(partidos)} partidos")


if __name__ == "__main__":
    main()
