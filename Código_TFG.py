"""
Pipeline de Optimización de Carteras bajo Volatilidad y Riesgos Extremos

TFG - Universidad Nebrija, Grado en Matemáticas Aplicadas
Autor: Pablo Ruiz

El pipeline se divide en 6 módulos secuenciales:
  Módulo 1 - Descarga y preparación de datos (yfinance)
  Módulo 2 - Estimación GARCH/GJR-GARCH con distribución t-Student
  Módulo 3 - EVT-POT: ajuste GPD sobre residuos estandarizados
  Módulo 4 - Cópula t-Student multivariante (rho via tau Kendall, nu via MLE)
  Módulo 5 - Simulación Monte Carlo + optimización CVaR (Rockafellar-Uryasev)
  Módulo 6 - Backtesting con ventana deslizante (Christoffersen + Acerbi-Szekely)

Separación estricta entrenamiento/backtesting para evitar data leakage:
  Entrenamiento : 2015-01-01 - 2020-12-31
  Backtesting   : 2021-01-01 - 2024-12-31
"""

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import seaborn as sns
import yfinance as yf
from arch import arch_model
from scipy import stats
from scipy.optimize import linprog, minimize
from scipy.stats import chi2, multivariate_t
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

warnings.filterwarnings('ignore')
np.random.seed(42)


# PARÁMETROS GLOBALES


TICKERS = ['NVDA', 'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'TSLA', 'SPY', 'GLD']

NOMBRES = {
    'NVDA':  'Nvidia',
    'AAPL':  'Apple',
    'MSFT':  'Microsoft',
    'GOOGL': 'Alphabet',
    'AMZN':  'Amazon',
    'META':  'Meta',
    'TSLA':  'Tesla',
    'SPY':   'S&P 500 (SPY)',
    'GLD':   'Oro (GLD)',
}

FECHA_INICIO     = '2015-01-01'
FECHA_FIN        = '2024-12-31'
FECHA_TRAIN_FIN  = '2020-12-31'   # fin del periodo de entrenamiento

COLORES = ['#e63946', '#457b9d', '#2a9d8f', '#e9c46a',
           '#f4a261', '#264653', '#a8dadc', '#1d3557', '#228B22']

UMBRAL_PERCENTIL = 90    # percentil 90 como umbral EVT (sección 3.3.3 del TFG)
ALPHA_CVAR       = 0.95  # nivel de confianza principal
ALPHA_CVAR_99    = 0.99  # nivel de confianza para análisis de sensibilidad

# Especificaciones GARCH disponibles para la respecificación automática
SPECS = [
    ('GARCH(1,1)-C',      dict(mean='Constant', vol='Garch', o=0)),
    ('GARCH(1,1)-AR',     dict(mean='AR',       vol='Garch', o=0)),
    ('GJR-GARCH(1,1)-C',  dict(mean='Constant', vol='Garch', o=1)),
    ('GJR-GARCH(1,1)-AR', dict(mean='AR',       vol='Garch', o=1)),
]



# MÓDULO 1: DESCARGA Y PREPARACIÓN DE DATOS


def descargar_datos(tickers, inicio, fin):
    """Descarga precios de cierre ajustados y calcula retornos logarítmicos."""
    
    print("MÓDULO 1: DESCARGA Y PREPARACIÓN DE DATOS")
    
    print(f"\nDescargando datos desde Yahoo Finance...")
    print(f"Periodo: {inicio} - {fin}")
    print(f"Activos: {', '.join(tickers)}\n")

    datos_raw = yf.download(tickers, start=inicio, end=fin, auto_adjust=True)['Close']
    datos_raw = datos_raw[tickers]
    datos_raw.columns = [NOMBRES.get(t, t) for t in tickers]

    print(f"Datos descargados: {datos_raw.shape[0]} observaciones x {datos_raw.shape[1]} activos")

    datos_raw = datos_raw.dropna()

    print(f"Observaciones tras eliminar días incompletos: {datos_raw.shape[0]}")
    print(f"Periodo efectivo: {datos_raw.index[0].date()} - {datos_raw.index[-1].date()}")

    retornos = np.log(datos_raw / datos_raw.shift(1)).dropna()

    print(f"Retornos logarítmicos calculados: {retornos.shape[0]} observaciones")
    print(f"Activos: {retornos.columns.tolist()}")

    return datos_raw, retornos


def estadisticas_descriptivas(retornos):
    """Tabla de estadísticas descriptivas: media, volatilidad, asimetría, curtosis."""
    
    print("ESTADÍSTICAS DESCRIPTIVAS DE LOS RETORNOS")
    

    stats_df = pd.DataFrame({
        'Media (%)':       retornos.mean() * 100,
        'Vol. diaria (%)': retornos.std() * 100,
        'Vol. anual (%)':  retornos.std() * np.sqrt(252) * 100,
        'Asimetría':       retornos.skew(),
        'Curtosis':        retornos.kurt() + 3,
        'Mínimo (%)':      retornos.min() * 100,
        'Máximo (%)':      retornos.max() * 100,
    })

    print(stats_df.round(4).to_string())

    print("\nActivos con colas pesadas (Curtosis > 3):")
    for activo, kurt in stats_df[stats_df['Curtosis'] > 3]['Curtosis'].items():
        print(f"   {activo}: K = {kurt:.2f}")

    return stats_df


def grafico_precios_normalizados(precios):
    fig, ax = plt.subplots(figsize=(14, 7))
    precios_norm = precios / precios.iloc[0] * 100

    for i, col in enumerate(precios_norm.columns):
        ax.plot(precios_norm.index, precios_norm[col],
                label=col, color=COLORES[i % len(COLORES)], linewidth=1.5, alpha=0.85)

    ymax = ax.get_ylim()[1]
    for fecha, (label, color) in {
        '2020-03-23': ('COVID\nMínimo', 'red'),
        '2022-01-03': ('Bear Market\n2022', 'orange'),
        '2023-01-01': ('Rally IA\n2023', 'green'),
    }.items():
        ax.axvline(pd.Timestamp(fecha), color=color, linestyle='--', alpha=0.6, linewidth=1)
        ax.text(pd.Timestamp(fecha), ymax * 0.95, label, fontsize=7, color=color, ha='center')

    ax.set_title(f'Evolución de Precios Normalizados (Base 100 = Enero {precios.index[0].year})',
                 fontsize=13, fontweight='bold', pad=15)
    ax.set_xlabel('Fecha')
    ax.set_ylabel('Precio Normalizado (Base 100)')
    ax.legend(loc='upper left', fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    ax.set_facecolor('#f8f9fa')
    fig.patch.set_facecolor('white')
    plt.tight_layout()
    plt.savefig('C:/Users/pablo/TFG/graficos/precios_normalizados.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Gráfico guardado: precios_normalizados.png")


def grafico_retornos(retornos):
    n_activos = len(retornos.columns)
    n_filas = (n_activos + 2) // 3
    fig, axes = plt.subplots(n_filas, 3, figsize=(16, 4 * n_filas))
    if n_filas == 1:
        axes = axes.reshape(1, -1)
    axes_flat = axes.flatten()
    for i in range(n_activos, len(axes_flat)):
        axes_flat[i].set_visible(False)
    for i, col in enumerate(retornos.columns):
        ax = axes_flat[i]
        ax.plot(retornos.index, retornos[col] * 100,
                color=COLORES[i % len(COLORES)], linewidth=0.6, alpha=0.8)
        ax.axhline(0, color='black', linewidth=0.5)
        ax.set_title(col, fontsize=10, fontweight='bold')
        ax.set_ylabel('Retorno (%)')
        ax.grid(True, alpha=0.3)
        ax.set_facecolor('#f8f9fa')
        vol = retornos[col].std() * np.sqrt(252) * 100
        ax.set_xlabel(f'Vol. anual: {vol:.1f}%', fontsize=8)
    anio_ini = retornos.index[0].year
    anio_fin = retornos.index[-1].year
    fig.suptitle(
        f'Retornos Logarítmicos Diarios ({anio_ini}-{anio_fin}) - Periodo de Entrenamiento\n'
        'Evidencia de Volatility Clustering',
        fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig('C:/Users/pablo/TFG/graficos/retornos_diarios.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Gráfico guardado: retornos_diarios.png")


def grafico_distribucion_vs_normal(retornos):
    n_activos = len(retornos.columns)
    n_filas = (n_activos + 2) // 3
    fig, axes = plt.subplots(n_filas, 3, figsize=(16, 4 * n_filas))
    if n_filas == 1:
        axes = axes.reshape(1, -1)
    axes_flat = axes.flatten()
    for i in range(n_activos, len(axes_flat)):
        axes_flat[i].set_visible(False)
    for i, col in enumerate(retornos.columns):
        ax = axes_flat[i]
        r = retornos[col].dropna()
        mu, sigma = r.mean() * 100, r.std() * 100
        xlim = 5 * sigma
        ax.set_xlim(-xlim, xlim)
        n, bins_edges, _ = ax.hist(r * 100, bins=50, density=False,
                                   color=COLORES[i % len(COLORES)], alpha=0.6,
                                   label='Empírico', range=(-xlim, xlim))
        bin_width = bins_edges[1] - bins_edges[0]
        x = np.linspace(-xlim, xlim, 300)
        ax.plot(x, stats.norm.pdf(x, mu, sigma) * len(r) * bin_width,
                'k-', linewidth=2, label='Normal')
        kurt = r.kurt() + 3
        ax.set_title(f'{col}\nK={kurt:.2f} | Asim={r.skew():.2f}', fontsize=9, fontweight='bold')
        ax.set_xlabel('Retorno diario (%)', fontsize=7)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        ax.set_facecolor('#f8f9fa')
    fig.suptitle('Distribución Empírica vs Normal - Evidencia de Colas Pesadas',
                 fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig('C:/Users/pablo/TFG/graficos/distribucion_vs_normal.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Gráfico guardado: distribucion_vs_normal.png")


def grafico_correlacion(retornos):
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(retornos.corr(), annot=True, fmt='.2f', cmap='RdYlGn',
                center=0, vmin=-1, vmax=1, ax=ax,
                linewidths=0.5, annot_kws={'size': 8})
    anio_ini = retornos.index[0].year
    anio_fin = retornos.index[-1].year
    ax.set_title(f'Matriz de Correlación de Pearson - Retornos Diarios {anio_ini}-{anio_fin}',
                 fontsize=11, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig('C:/Users/pablo/TFG/graficos/correlacion_pearson.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Gráfico guardado: correlacion_pearson.png")


def guardar_datos_m1(precios, retornos):
    precios.to_csv('C:/Users/pablo/TFG/datos/precios_limpios.csv')
    retornos.to_csv('C:/Users/pablo/TFG/datos/retornos_log.csv')
    print("\nDatos guardados: precios_limpios.csv y retornos_log.csv")



# MÓDULO 2: ESTIMACIÓN GARCH/GJR-GARCH CON DISTRIBUCIÓN t-STUDENT
# Se prueban 4 especificaciones en orden creciente de complejidad:
#   1. GARCH(1,1) media constante
#   2. GARCH(1,1) media AR(1)         - corrige autocorrelación residual
#   3. GJR-GARCH(1,1) media constante - captura efecto leverage asimétrico
#   4. GJR-GARCH(1,1) media AR(1)
# Se selecciona la más simple que produce residuos IID (Ljung-Box + ARCH-LM).
# Sección 3.2 del TFG.


def _ajustar_garch(r, mean='Constant', vol='Garch', o=0):
    """Ajusta un modelo GARCH y devuelve resultados y tests de diagnóstico IID."""
    modelo = arch_model(r, vol=vol, p=1, o=o, q=1, mean=mean, dist='t')
    res    = modelo.fit(disp='off')
    z_t    = res.std_resid.dropna()
    lb_pvalor = acorr_ljungbox(z_t, lags=[10], return_df=True)['lb_pvalue'].values[0]
    lm_pvalor = het_arch(z_t, nlags=10)[1]
    iid_ok    = (lb_pvalor > 0.05 and lm_pvalor > 0.05)
    return res, z_t, lb_pvalor, lm_pvalor, iid_ok


def estimar_garch(retornos):
    """
    Estima el mejor modelo GARCH para cada activo mediante respecificación progresiva.
    Selecciona la especificación más simple que produce residuos IID.
    Ecuaciones (19)-(22) del TFG.
    """
    
    print("MÓDULO 2: ESTIMACIÓN GARCH/GJR-GARCH - t-Student")
    

    resultados    = {}
    residuos      = pd.DataFrame(index=retornos.index)
    volatilidades = pd.DataFrame(index=retornos.index)
    tabla_params  = []

    for activo in retornos.columns:
        r = retornos[activo].dropna() * 100

        res, z_t, lb_pvalor, lm_pvalor, iid_ok = None, None, None, None, False
        especificacion = SPECS[0][0]

        for nombre_spec, kwargs in SPECS:
            r_tmp, z_tmp, lb_tmp, lm_tmp, iid_tmp = _ajustar_garch(r, **kwargs)
            if res is None:
                res, z_t, lb_pvalor, lm_pvalor, especificacion = r_tmp, z_tmp, lb_tmp, lm_tmp, nombre_spec
            if iid_tmp:
                res, z_t, lb_pvalor, lm_pvalor, iid_ok, especificacion = (
                    r_tmp, z_tmp, lb_tmp, lm_tmp, True, nombre_spec)
                if nombre_spec != SPECS[0][0]:
                    print(f"   [{activo}] Respecificado a {nombre_spec} - IID OK")
                break

        omega    = res.params['omega']
        alpha    = res.params['alpha[1]']
        gamma    = res.params.get('gamma[1]', 0.0)
        beta     = res.params['beta[1]']
        nu       = res.params['nu']
        mu_param = res.params.get('mu', res.params.get('Const', 0.0))

        # Persistencia total: alpha + gamma/2 + beta (coincide con alpha+beta cuando gamma=0)
        persistencia = alpha + gamma / 2 + beta
        var_lp       = omega / (1 - persistencia) if persistencia < 1 else np.inf

        residuos[activo]      = res.std_resid.reindex(retornos.index)
        volatilidades[activo] = res.conditional_volatility.reindex(retornos.index)

        estacionario = "OK" if persistencia < 1 else "NO"
        iid_str      = "OK" if iid_ok else "NO"

        tabla_params.append({
            'Activo':        activo,
            'Especif.':      especificacion,
            'mu':            round(mu_param, 6),
            'omega':         round(omega, 6),
            'alpha':         round(alpha, 4),
            'gamma':         round(gamma, 4),
            'beta':          round(beta, 4),
            'Persistencia':  round(persistencia, 4),
            'nu':            round(nu, 2),
            'var_LP':        round(var_lp, 4) if np.isfinite(var_lp) else np.nan,
            'Estacionario':  estacionario,
            'p-val LB':      round(lb_pvalor, 4),
            'p-val LM':      round(lm_pvalor, 4),
            'IID':           iid_str
        })

        resultados[activo] = res

        gamma_str = f"  gamma={gamma:.4f}" if gamma != 0.0 else ""
        print(f"\n{activo} [{especificacion}]:")
        print(f"   omega={omega:.6f}  alpha={alpha:.4f}{gamma_str}  beta={beta:.4f}"
              f"  persist={persistencia:.4f}  nu={nu:.2f}  [{estacionario}]")
        print(f"   LB p={lb_pvalor:.4f}  LM p={lm_pvalor:.4f}  IID: {iid_str}")

    tabla_params = pd.DataFrame(tabla_params).set_index('Activo')
    
    print("TABLA RESUMEN GARCH(1,1)")
    
    print(tabla_params.to_string())

    no_iid = tabla_params[tabla_params['IID'] == 'NO'].index.tolist()
    if no_iid:
        print(f"\nADVERTENCIA: activos sin IID tras respecificación: {no_iid}")

    return resultados, residuos, volatilidades, tabla_params


def grafico_volatilidad_condicional(volatilidades):
    n = len(volatilidades.columns)
    n_filas = (n + 2) // 3
    fig, axes = plt.subplots(n_filas, 3, figsize=(16, 4 * n_filas))
    if n_filas == 1:
        axes = axes.reshape(1, -1)
    axes_flat = axes.flatten()
    for i in range(n, len(axes_flat)):
        axes_flat[i].set_visible(False)
    for i, activo in enumerate(volatilidades.columns):
        ax = axes_flat[i]
        ax.plot(volatilidades.index, volatilidades[activo],
                color=COLORES[i % len(COLORES)], linewidth=0.8, alpha=0.9)
        for fecha in ['2020-03-23', '2022-01-03']:
            ax.axvline(pd.Timestamp(fecha), color='red', linestyle='--', alpha=0.5, linewidth=0.8)
        ax.set_title(activo, fontsize=10, fontweight='bold')
        ax.set_ylabel('sigma_t (%)', fontsize=8)
        ax.set_xlabel('Fecha', fontsize=7)
        ax.grid(True, alpha=0.3)
        ax.set_facecolor('#f8f9fa')
    fig.suptitle('Volatilidad Condicional GARCH(1,1) - Volatility Clustering',
                 fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig('C:/Users/pablo/TFG/graficos/volatilidad_condicional.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Gráfico guardado: volatilidad_condicional.png")


def grafico_residuos(residuos):
    n = len(residuos.columns)
    n_filas = (n + 2) // 3
    fig, axes = plt.subplots(n_filas, 3, figsize=(16, 4 * n_filas))
    if n_filas == 1:
        axes = axes.reshape(1, -1)
    axes_flat = axes.flatten()
    for i in range(n, len(axes_flat)):
        axes_flat[i].set_visible(False)
    for i, activo in enumerate(residuos.columns):
        ax = axes_flat[i]
        ax.plot(residuos.index, residuos[activo],
                color=COLORES[i % len(COLORES)], linewidth=0.5, alpha=0.7)
        ax.axhline(0,  color='black', linewidth=0.5)
        ax.axhline( 3, color='red', linestyle='--', linewidth=0.8, alpha=0.5)
        ax.axhline(-3, color='red', linestyle='--', linewidth=0.8, alpha=0.5)
        ax.set_title(activo, fontsize=10, fontweight='bold')
        ax.set_ylabel('z_t', fontsize=8)
        ax.set_xlabel('Fecha', fontsize=7)
        ax.grid(True, alpha=0.3)
        ax.set_facecolor('#f8f9fa')
    fig.suptitle('Residuos Estandarizados GARCH(1,1) - Verificación IID',
                 fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig('C:/Users/pablo/TFG/graficos/residuos_garch.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Gráfico guardado: residuos_garch.png")


def grafico_distribucion_residuos(residuos):
    n = len(residuos.columns)
    n_filas = (n + 2) // 3
    fig, axes = plt.subplots(n_filas, 3, figsize=(16, 4 * n_filas))
    if n_filas == 1:
        axes = axes.reshape(1, -1)
    axes_flat = axes.flatten()
    for i in range(n, len(axes_flat)):
        axes_flat[i].set_visible(False)
    for i, activo in enumerate(residuos.columns):
        ax = axes_flat[i]
        z = residuos[activo].dropna()
        mu, sigma = z.mean(), z.std()
        n_obs, bins_edges, _ = ax.hist(z, bins=50, density=False,
                                       color=COLORES[i % len(COLORES)], alpha=0.6, label='Residuos')
        bin_width = bins_edges[1] - bins_edges[0]
        x = np.linspace(z.min(), z.max(), 300)
        ax.plot(x, stats.norm.pdf(x, mu, sigma) * len(z) * bin_width,
                'k-', linewidth=2, label='Normal')
        kurt = z.kurt() + 3
        ax.set_title(f'{activo}\nK={kurt:.2f}', fontsize=9, fontweight='bold')
        ax.set_xlabel('Residuo estandarizado', fontsize=7)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        ax.set_facecolor('#f8f9fa')
    fig.suptitle('Distribución Residuos GARCH - Colas Pesadas Residuales',
                 fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig('C:/Users/pablo/TFG/graficos/distribucion_residuos.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Gráfico guardado: distribucion_residuos.png")


def guardar_datos_m2(residuos, volatilidades, tabla_params):
    residuos.to_csv('C:/Users/pablo/TFG/datos/residuos_garch.csv')
    volatilidades.to_csv('C:/Users/pablo/TFG/datos/volatilidades_garch.csv')
    tabla_params.to_csv('C:/Users/pablo/TFG/datos/params_garch.csv')
    print("\nDatos guardados: residuos_garch.csv, volatilidades_garch.csv, params_garch.csv")



# MÓDULO 3: EVT - TEORÍA DEL VALOR EXTREMO (POT - GPD)
# Secciones 3.1.2 y 3.3.1 del TFG


def gpd_loglik(params, excesos):
    """
    Log-verosimilitud negativa de la GPD para minimizar.
    Ecuación (44) del TFG.
    """
    xi, beta = params
    if beta <= 0:
        return 1e10
    if xi != 0:
        arg = 1 + xi * excesos / beta
        if np.any(arg <= 0):
            return 1e10
        return np.sum(np.log(beta) + (1 + 1 / xi) * np.log(arg))
    else:
        return np.sum(np.log(beta) + excesos / beta)


def ajustar_gpd(excesos):
    """
    Ajusta la GPD por máxima verosimilitud sobre los excesos.
    Punto de partida: estimación por método de momentos (Embrechts et al. 1997).
    Ecuación (44) del TFG.
    """
    mu_e  = np.mean(excesos)
    var_e = np.var(excesos)

    # Estimación inicial por método de momentos (Embrechts et al. 1997)
    xi0   = 0.5 * (1 - mu_e**2 / var_e)
    beta0 = 0.5 * mu_e * (mu_e**2 / var_e + 1)
    xi0   = max(xi0, 0.01)
    beta0 = max(beta0, 0.01)

    res = minimize(gpd_loglik, x0=[xi0, beta0], args=(excesos,),
                   method='Nelder-Mead',
                   options={'xatol': 1e-8, 'fatol': 1e-8, 'maxiter': 10000})

    xi, beta = res.x
    return xi, beta


def var_gpd(u, xi, beta, n, Nu, alpha):
    """
    VaR analítico mediante GPD.
    Ecuación (9) del TFG.
    """
    return u + (beta / xi) * ((n / Nu * (1 - alpha))**(-xi) - 1)


def cvar_gpd(var_alpha, u, xi, beta):
    """
    CVaR analítico mediante GPD.
    Ecuación (10) del TFG.
    """
    return var_alpha / (1 - xi) + (beta - xi * u) / (1 - xi)


def estimar_evt(residuos, garch_resultados, retornos):
    """
    Aplica EVT-POT sobre los residuos estandarizados GARCH.
    Umbral: percentil 90 uniforme para todos los activos (sección 3.3.3 del TFG).
    """
    
    print("MÓDULO 3: EVT - TEORÍA DEL VALOR EXTREMO (POT)")
    print(f"Umbral: percentil {UMBRAL_PERCENTIL}")
    

    tabla_evt  = []
    params_evt = {}

    for activo in residuos.columns:
        z = residuos[activo].dropna()
        n = len(z)

        # Umbral u = percentil 90 de los residuos estandarizados
        u = np.percentile(z, UMBRAL_PERCENTIL)

        # Excesos sobre el umbral: E_u = {z_t : z_t > u} - Ecuación (33) del TFG
        excesos = z[z > u] - u
        Nu      = len(excesos)

        # Se requieren al menos 50 excesos para ajustar la GPD con precisión
        assert Nu >= 50, f"{activo}: Nu={Nu} < 50, insuficientes excesos para ajustar GPD"

        # Ajuste GPD por MLE - Ecuación (34) del TFG
        xi, beta = ajustar_gpd(excesos.values)

        # VaR y CVaR analíticos - Ecuaciones (9) y (10) del TFG
        var_95  = var_gpd(u, xi, beta, n, Nu, ALPHA_CVAR)
        cvar_95 = cvar_gpd(var_95, u, xi, beta)
        var_99  = var_gpd(u, xi, beta, n, Nu, ALPHA_CVAR_99)
        cvar_99 = cvar_gpd(var_99, u, xi, beta)

        # Parámetros para el Módulo 4 (PIT)
        params_evt[activo] = {
            'u': u, 'xi': xi, 'beta': beta, 'n': n, 'Nu': Nu
        }

        cola_pesada = "Sí" if xi > 0 else "NO"

        tabla_evt.append({
            'Activo':       activo,
            'u (p90)':      round(u, 4),
            'Nu':           Nu,
            'xi':           round(xi, 4),
            'beta':         round(beta, 4),
            'Cola pesada':  cola_pesada,
            'VaR 95%':      round(var_95, 4),
            'CVaR 95%':     round(cvar_95, 4),
            'VaR 99%':      round(var_99, 4),
            'CVaR 99%':     round(cvar_99, 4),
        })

        print(f"\n{activo}:")
        print(f"   u={u:.4f}  Nu={Nu}  xi={xi:.4f}  beta={beta:.4f}  Cola pesada: {cola_pesada}")
        print(f"   VaR 95%={var_95:.4f}  CVaR 95%={cvar_95:.4f}")
        print(f"   VaR 99%={var_99:.4f}  CVaR 99%={cvar_99:.4f}")

    tabla_evt = pd.DataFrame(tabla_evt).set_index('Activo')

    
    print("TABLA RESUMEN EVT-GPD")
    
    print(tabla_evt.to_string())

    return tabla_evt, params_evt


def grafico_mep(residuos):
    """
    Gráfico de Exceso Medio (Mean Excess Plot) para cada activo.
    Herramienta de selección del umbral - Sección 2.3.3 del TFG.
    Ecuación (8): e(u) = E[Z - u | Z > u]
    """
    n = len(residuos.columns)
    n_filas = (n + 2) // 3
    fig, axes = plt.subplots(n_filas, 3, figsize=(16, 4 * n_filas))
    if n_filas == 1:
        axes = axes.reshape(1, -1)
    axes_flat = axes.flatten()
    for i in range(n, len(axes_flat)):
        axes_flat[i].set_visible(False)

    for i, activo in enumerate(residuos.columns):
        ax = axes_flat[i]
        z  = residuos[activo].dropna().values
        z_sorted = np.sort(z)

        umbrales     = z_sorted[int(0.5 * len(z)):int(0.95 * len(z))]
        exceso_medio = [np.mean(z[z > u_] - u_) for u_ in umbrales]

        ax.plot(umbrales, exceso_medio, color=COLORES[i % len(COLORES)], linewidth=1.2)

        u90 = np.percentile(z, UMBRAL_PERCENTIL)
        ax.axvline(u90, color='red', linestyle='--', linewidth=1.5, label=f'u=p{UMBRAL_PERCENTIL}')

        ax.set_title(activo, fontsize=10, fontweight='bold')
        ax.set_xlabel('Umbral u', fontsize=7)
        ax.set_ylabel('Exceso medio e(u)', fontsize=7)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        ax.set_facecolor('#f8f9fa')

    fig.suptitle('Gráfico de Exceso Medio (MEP) - Selección del Umbral EVT',
                 fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig('C:/Users/pablo/TFG/graficos/mep_evt.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Gráfico guardado: mep_evt.png")


def grafico_qqplot_gpd(residuos, params_evt):
    """
    QQ-plot: cuantiles empíricos vs cuantiles GPD ajustada sobre excesos.
    Valida la bondad del ajuste de la GPD - Sección 3.3.1 del TFG.
    """
    n = len(residuos.columns)
    n_filas = (n + 2) // 3
    fig, axes = plt.subplots(n_filas, 3, figsize=(16, 4 * n_filas))
    if n_filas == 1:
        axes = axes.reshape(1, -1)
    axes_flat = axes.flatten()
    for i in range(n, len(axes_flat)):
        axes_flat[i].set_visible(False)

    for i, activo in enumerate(residuos.columns):
        ax   = axes_flat[i]
        z    = residuos[activo].dropna()
        p    = params_evt[activo]
        u, xi, beta = p['u'], p['xi'], p['beta']

        excesos = np.sort(z[z > u].values - u)
        Nu      = len(excesos)

        probs = np.arange(1, Nu + 1) / (Nu + 1)

        # Cuantiles teóricos GPD: G^{-1}(p) = beta/xi * ((1-p)^{-xi} - 1)
        if xi != 0:
            q_teo = beta / xi * ((1 - probs)**(-xi) - 1)
        else:
            q_teo = -beta * np.log(1 - probs)

        ax.scatter(q_teo, excesos, color=COLORES[i % len(COLORES)],
                   s=10, alpha=0.6, label='Excesos')
        lim = max(excesos.max(), q_teo.max())
        ax.plot([0, lim], [0, lim], 'k--', linewidth=1, label='y=x')

        ax.set_title(activo, fontsize=10, fontweight='bold')
        ax.set_xlabel('Cuantiles teóricos GPD', fontsize=7)
        ax.set_ylabel('Cuantiles empíricos', fontsize=7)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        ax.set_facecolor('#f8f9fa')

    fig.suptitle('QQ-Plot GPD - Validación del Ajuste EVT',
                 fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig('C:/Users/pablo/TFG/graficos/qqplot_gpd.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Gráfico guardado: qqplot_gpd.png")


def guardar_datos_m3(tabla_evt, params_evt):
    tabla_evt.to_csv('C:/Users/pablo/TFG/datos/params_evt.csv')

    rows = []
    for activo, p in params_evt.items():
        rows.append({'Activo': activo, 'u': p['u'], 'xi': p['xi'],
                     'beta': p['beta'], 'n': p['n'], 'Nu': p['Nu']})
    pd.DataFrame(rows).set_index('Activo').to_csv('C:/Users/pablo/TFG/datos/params_gpd.csv')

    print("\nDatos guardados: params_evt.csv y params_gpd.csv")

    # Análisis de excesos durante el periodo COVID (febrero-abril 2020)
    covid_start = '2020-02-01'
    covid_end   = '2020-04-30'
    print("\n--- Excesos COVID por activo ---")
    for activo in residuos.columns:
        mask_covid = (residuos.index >= covid_start) & (residuos.index <= covid_end)
        mask_exc   = residuos[activo] > params_evt[activo]['u']
        n_covid    = (mask_covid & mask_exc).sum()
        n_total    = mask_exc.sum()
        print(f"{activo}: {n_covid}/{n_total} excesos COVID ({100*n_covid/n_total:.1f}%)")



# MÓDULO 4: CÓPULA t-STUDENT MULTIVARIANTE
# Secciones 3.3.2 y 3.3.3 del TFG


def pit_hibrida(z, u, xi, beta, n, Nu):
    """
    CDF híbrida semiparamétrica para la PIT.
    Ecuación (45) del TFG:
      - Cola superior (z > u): GPD paramétrica
      - Cuerpo (z <= u):       CDF empírica
    """
    z = np.array(z)
    u_pit = np.zeros(len(z))
    mask_cola = z > u

    if xi != 0:
        u_pit[mask_cola] = (
            1 - (Nu / n) * (1 + xi * (z[mask_cola] - u) / beta) ** (-1 / xi)
        )
    else:
        u_pit[mask_cola] = 1 - (Nu / n) * np.exp(-(z[mask_cola] - u) / beta)

    # Cuerpo: CDF empírica vectorizada via searchsorted
    z_sorted = np.sort(z)
    idx_emp = np.searchsorted(z_sorted, z[~mask_cola], side='right')
    u_pit[~mask_cola] = idx_emp / len(z)

    return np.clip(u_pit, 1e-6, 1 - 1e-6)


def calcular_pit(residuos, params_evt):
    """
    Aplica la PIT a todos los activos.
    Devuelve matriz U de variables uniformes en [0,1].
    Sección 3.3.2 del TFG.
    """
    
    print("MÓDULO 4: CÓPULA t-STUDENT MULTIVARIANTE")
    
    print("\nPaso 1: Transformada de Probabilidad Integral (PIT)...")

    U = pd.DataFrame(index=residuos.index)

    for activo in residuos.columns:
        z     = residuos[activo].dropna()
        p     = params_evt[activo]
        u_pit = pit_hibrida(z.values, p['u'], p['xi'], p['beta'], p['n'], p['Nu'])
        U[activo] = pd.Series(u_pit, index=z.index)

    U = U.dropna()
    print(f"   Matriz U generada: {U.shape[0]} observaciones x {U.shape[1]} activos")
    print(f"   Rango de U: [{U.values.min():.4f}, {U.values.max():.4f}] (debe ser ~[0,1])")

    return U


def tau_kendall_matriz(U):
    """
    Calcula la matriz de tau de Kendall por pares.
    Ecuación (46) del TFG. Usada para estimación inicial de rho de la cópula t-Student.
    """
    print("\nPaso 2: Calculando matriz de tau de Kendall...")

    activos = U.columns
    n       = len(activos)
    tau_mat = pd.DataFrame(np.eye(n), index=activos, columns=activos)

    for i in range(n):
        for j in range(i + 1, n):
            tau, _ = stats.kendalltau(U.iloc[:, i].values, U.iloc[:, j].values)
            tau_mat.iloc[i, j] = tau
            tau_mat.iloc[j, i] = tau

    print("   Tau de Kendall calculada.")
    return tau_mat


def rho_inicial_de_tau(tau_mat):
    """
    Estimación inicial de rho de la cópula t-Student a partir de tau de Kendall.
    Ecuación (26) del TFG: rho_ij = sin(pi * tau_ij / 2)
    """
    rho = np.sin(np.pi / 2 * tau_mat.values)
    np.fill_diagonal(rho, 1.0)
    return rho


def loglik_t_copula_nu(nu, U, rho_mat):
    """
    Log-verosimilitud negativa de la cópula t-Student fijando rho.
    Optimiza únicamente nu (1 parámetro escalar).
    """
    if nu < 2.01:
        return 1e10

    d = U.shape[1]

    try:
        eigvals = np.linalg.eigvals(rho_mat)
        if np.any(eigvals <= 1e-8):
            return 1e10

        t_obs    = stats.t.ppf(U, df=nu)
        ll_multi = stats.multivariate_t.logpdf(t_obs, loc=np.zeros(d),
                                               shape=rho_mat, df=nu)
        ll_uni   = np.sum(stats.t.logpdf(t_obs, df=nu), axis=1)
        return -(ll_multi - ll_uni).sum()

    except Exception:
        return 1e10


def estimar_copula_t(U, tau_mat):
    """
    Estima la cópula t-Student multivariante.
    Paso 3 de la Sección 3.3.3 del TFG:
      1. Estimación inicial de rho via tau de Kendall (fórmula cerrada)
      2. Optimización de nu por máxima verosimilitud (L-BFGS-B)
    """
    print("\nPaso 3: Estimando cópula t-Student...")
    print("   3a. Calculando rho via tau de Kendall...")

    rho_opt = rho_inicial_de_tau(tau_mat)

    # Corrección de Higham si la matriz no es definida positiva
    eigvals = np.linalg.eigvals(rho_opt)
    if np.any(eigvals <= 0):
        rho_opt = rho_opt + (-eigvals.min() + 1e-6) * np.eye(rho_opt.shape[0])
        rho_opt = rho_opt / np.sqrt(np.diag(rho_opt)[:, None] * np.diag(rho_opt)[None, :])

    print("   3b. Optimizando nu por máxima verosimilitud...")

    U_vals = U.values

    res = minimize(loglik_t_copula_nu, x0=[5.0], args=(U_vals, rho_opt),
                   method='L-BFGS-B', bounds=[(2.01, 50)],
                   options={'ftol': 1e-6, 'maxiter': 200})

    nu_opt = res.x[0]
    loglik = -res.fun

    print(f"   nu óptimo = {nu_opt:.4f}")
    print(f"   Log-verosimilitud = {loglik:.4f}")

    return nu_opt, rho_opt, loglik


def calcular_aic_bic(loglik, n_params, T):
    """
    Criterios AIC y BIC para selección de cópula.
    AIC = -2*L + 2*k  /  BIC = -2*L + k*ln(n).
    Ecuación (21) del TFG.
    """
    aic = -2 * loglik + 2 * n_params
    bic = -2 * loglik + n_params * np.log(T)
    return aic, bic


def rho_spearman_empirica(U):
    """Rho de Spearman empírica sobre las series uniformizadas (validación del ajuste)."""
    return U.corr(method='spearman')


def rho_spearman_teorica_t(rho_mat, nu):
    """
    Rho de Spearman teórica de la cópula t-Student.
    Aproximación para cópulas elípticas: rho_S = (6/pi) * arcsin(rho/2).
    """
    d    = rho_mat.shape[0]
    rhos = np.zeros_like(rho_mat)
    for i in range(d):
        for j in range(d):
            rhos[i, j] = 1.0 if i == j else (6 / np.pi) * np.arcsin(rho_mat[i, j] / 2)
    return rhos


def validar_copula(U, rho_opt, nu_opt, activos):
    """
    Valida el ajuste de la cópula comparando rho_S teórica vs empírica.
    Sección 2.6.2 del TFG: discrepancia > 0.05 indica mal ajuste.
    """
    print("\nPaso 4: Validación - comparando rho Spearman teórica vs empírica...")

    rho_s_emp = rho_spearman_empirica(U)
    rho_s_teo = rho_spearman_teorica_t(rho_opt, nu_opt)

    discrepancias = []
    for i in range(len(activos)):
        for j in range(i + 1, len(activos)):
            emp  = rho_s_emp.iloc[i, j]
            teo  = rho_s_teo[i, j]
            disc = abs(emp - teo)
            discrepancias.append({
                'Par':           f"{activos[i]} - {activos[j]}",
                'rho_S emp':     round(emp, 4),
                'rho_S teo':     round(teo, 4),
                'Discrepancia':  round(disc, 4),
                'Ajuste':        'OK' if disc < 0.05 else 'REVISAR'
            })

    df_disc = pd.DataFrame(discrepancias)
    n_mal   = (df_disc['Ajuste'] == 'REVISAR').sum()

    print(f"   Pares con discrepancia > 0.05: {n_mal} de {len(discrepancias)}")
    if n_mal == 0:
        print("   Ajuste de la cópula: CORRECTO")
    else:
        print("   ADVERTENCIA: algunos pares tienen discrepancia elevada")

    return df_disc


def grafico_tau_kendall(tau_mat):
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(tau_mat, annot=True, fmt='.2f', cmap='RdYlGn',
                center=0, vmin=-1, vmax=1, ax=ax,
                linewidths=0.5, annot_kws={'size': 8})
    ax.set_title('Matriz de tau de Kendall - Dependencia No Paramétrica',
                 fontsize=11, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig('C:/Users/pablo/TFG/graficos/tau_kendall.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Gráfico guardado: tau_kendall.png")


def grafico_rho_copula(rho_opt, activos):
    rho_df = pd.DataFrame(rho_opt, index=activos, columns=activos)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(rho_df, annot=True, fmt='.2f', cmap='RdYlGn',
                center=0, vmin=-1, vmax=1, ax=ax,
                linewidths=0.5, annot_kws={'size': 8})
    ax.set_title('Matriz de Correlación Cópula t-Student - Dependencia Conjunta',
                 fontsize=11, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig('C:/Users/pablo/TFG/graficos/rho_copula.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Gráfico guardado: rho_copula.png")


def guardar_datos_m4(U, tau_mat, rho_opt, nu_opt, aic, bic, activos):
    U.to_csv('C:/Users/pablo/TFG/datos/uniformes_pit.csv')
    tau_mat.to_csv('C:/Users/pablo/TFG/datos/tau_kendall.csv')

    rho_df = pd.DataFrame(rho_opt, index=activos, columns=activos)
    rho_df.to_csv('C:/Users/pablo/TFG/datos/rho_copula.csv')

    pd.DataFrame({
        'Parametro': ['nu', 'AIC', 'BIC'],
        'Valor':     [round(nu_opt, 4), round(aic, 4), round(bic, 4)]
    }).to_csv('C:/Users/pablo/TFG/datos/params_copula.csv', index=False)

    print("\nDatos guardados: uniformes_pit.csv, tau_kendall.csv, rho_copula.csv, params_copula.csv")



# MÓDULO 5: SIMULACIÓN DE ESCENARIOS Y OPTIMIZACIÓN CVaR
# Secciones 3.2 y 3.3.4 del TFG


def inversa_pit_hibrida(u, u_umbral, xi, beta, n, Nu, z_empiricos):
    """
    Inversa de la CDF híbrida semiparamétrica (escalar).
    Ecuación (48) del TFG: z = F_i^{-1}(u)
      - Cola superior (u > 1 - Nu/n): inversa GPD
      - Cuerpo: cuantil empírico
    """
    prob_cola = Nu / n

    if u > 1 - prob_cola:
        p = (1 - u) / prob_cola
        z = u_umbral + beta / xi * (p ** (-xi) - 1) if xi != 0 else u_umbral - beta * np.log(p)
    else:
        z = np.quantile(z_empiricos, u)

    return z


def inversa_pit_hibrida_vec(u_array, u_umbral, xi, beta, n, Nu, z_empiricos):
    """
    Versión vectorizada de inversa_pit_hibrida.
    Procesa un array de valores u de una vez para mayor eficiencia.
    """
    prob_cola = Nu / n
    z         = np.zeros(len(u_array))
    mask_cola = u_array > 1 - prob_cola

    if mask_cola.any():
        p = (1 - u_array[mask_cola]) / prob_cola
        z[mask_cola] = (u_umbral + beta / xi * (p ** (-xi) - 1)
                        if xi != 0 else u_umbral - beta * np.log(p))

    if (~mask_cola).any():
        z[~mask_cola] = np.quantile(z_empiricos, u_array[~mask_cola])

    return z


def simular_escenarios(nu_opt, rho_opt, params_evt, residuos, garch_resultados,
                       n_escenarios=10000):
    """
    Simula n_escenarios de retornos conjuntos.
    Pasos de la Sección 3.3.4 del TFG:
      1. Simular de la cópula t-Student
      2. Aplicar inversa de la PIT para obtener residuos simulados
      3. Reintroducir dinámica GARCH: r_{i,k} = mu_i + sigma_{i,T+1} * z_{i,k}
    Ecuación (49) del TFG.
    """
    
    print("MÓDULO 5: SIMULACIÓN Y OPTIMIZACIÓN CVaR")
    
    print(f"\nPaso 1: Simulando {n_escenarios} escenarios con cópula t-Student...")

    activos = list(residuos.columns)
    d       = len(activos)

    # Simular de la cópula t-Student y convertir a uniformes via CDF marginal
    muestras_t = multivariate_t.rvs(loc=np.zeros(d), shape=rho_opt,
                                    df=nu_opt, size=n_escenarios)
    U_sim = stats.t.cdf(muestras_t, df=nu_opt)

    print("   Escenarios de cópula generados.")
    print("\nPaso 2: Aplicando inversa de la PIT...")

    Z_sim = np.zeros((n_escenarios, d))
    for j, activo in enumerate(activos):
        p     = params_evt[activo]
        z_emp = residuos[activo].dropna().values
        Z_sim[:, j] = inversa_pit_hibrida_vec(
            U_sim[:, j], p['u'], p['xi'], p['beta'], p['n'], p['Nu'], z_emp
        )

    print("   Residuos simulados obtenidos.")
    print("\nPaso 3: Reintroduciendo dinámica GARCH...")

    # r_{i,k} = mu_i + sigma_{i,T+1} * z_{i,k}  - Ecuación (49) del TFG
    R_sim = np.zeros((n_escenarios, d))
    for j, activo in enumerate(activos):
        res      = garch_resultados[activo]
        mu_i     = res.params.get('mu', res.params.get('Const', 0.0))
        sigma_T1 = np.sqrt(res.forecast(horizon=1).variance.iloc[-1, 0])
        R_sim[:, j] = (mu_i + sigma_T1 * Z_sim[:, j]) / 100

    print(f"   Matriz de retornos simulados: {R_sim.shape}")

    return R_sim, activos


def optimizar_cvar(R_sim, activos, alpha=0.95, w_max=0.30, retorno_minimo=None):
    """
    Optimización CVaR mediante Programación Lineal - formulación Rockafellar-Uryasev.
    Ecuación (42) del TFG.
    Variables: [w en R^d, zeta en R, u en R^n]
    Minimiza:  zeta + 1/(n*(1-alpha)) * sum(u_k)
    s.t.       u_k >= -R_k*w - zeta,  u_k >= 0,  sum(w_i) = 1,  0 <= w_i <= w_max
    """
    n, d = R_sim.shape
    mu   = R_sim.mean(axis=0)

    if retorno_minimo is None:
        retorno_minimo = mu.mean()

    c = np.concatenate([np.zeros(d), [1.0], np.ones(n) / (n * (1 - alpha))])

    # u_k >= -R_k*w - zeta  =>  -R_k*w - zeta - u_k <= 0
    A_ub = np.hstack([-R_sim, -np.ones((n, 1)), -np.eye(n)])
    b_ub = np.zeros(n)

    # Restricción de retorno mínimo: -mu*w <= -r_min
    A_ret = np.concatenate([-mu, [0], np.zeros(n)]).reshape(1, -1)
    b_ret = np.array([-retorno_minimo])

    A_ub = np.vstack([A_ub, A_ret])
    b_ub = np.concatenate([b_ub, b_ret])

    # sum(w_i) = 1
    A_eq = np.concatenate([np.ones(d), [0], np.zeros(n)]).reshape(1, -1)
    b_eq = np.array([1.0])

    bounds = [(0, w_max)] * d + [(None, None)] + [(0, None)] * n

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method='highs')

    if res.status != 0:
        print(f"   ADVERTENCIA: linprog status = {res.message}")

    return res.x[:d]


def cartera_markowitz(retornos_hist, activos, w_max=0.30, retorno_minimo=None):
    """
    Cartera de media-varianza de Markowitz clásico.
    Usa retornos históricos reales (supone normalidad implícita).
    Benchmark 2 - Sección 3.5.2 del TFG.
    """
    R_hist = retornos_hist[activos].dropna().values
    d      = len(activos)
    mu     = R_hist.mean(axis=0)
    Sigma  = np.cov(R_hist.T)

    if retorno_minimo is None:
        retorno_minimo = mu.mean()

    constraints = [
        {'type': 'eq',   'fun': lambda w: np.sum(w) - 1},
        {'type': 'ineq', 'fun': lambda w: mu @ w - retorno_minimo}
    ]
    bounds = [(0, w_max)] * d
    w0     = np.ones(d) / d

    res = minimize(lambda w: w @ Sigma @ w, w0, method='SLSQP',
                   bounds=bounds, constraints=constraints,
                   options={'ftol': 1e-9, 'maxiter': 1000})

    return res.x


def calcular_metricas_cartera(w, R_sim, alpha=0.95):
    """Calcula VaR, CVaR, retorno anualizado, volatilidad anualizada y Sharpe."""
    perdidas = -(R_sim @ w)
    var      = np.quantile(perdidas, alpha)
    cvar     = perdidas[perdidas > var].mean()
    retorno  = (R_sim @ w).mean() * 252
    vol      = (R_sim @ w).std() * np.sqrt(252)
    sharpe   = retorno / vol if vol > 0 else 0
    return {'VaR': var, 'CVaR': cvar, 'Retorno anual': retorno,
            'Volatilidad anual': vol, 'Sharpe': sharpe}


def grafico_pesos(w_cvar, w_markowitz, w_eq, activos):
    x     = np.arange(len(activos))
    width = 0.25

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(x - width, w_cvar,      width, label='CVaR-GARCH-EVT', color='#e63946', alpha=0.85)
    ax.bar(x,         w_markowitz, width, label='Markowitz',       color='#457b9d', alpha=0.85)
    ax.bar(x + width, w_eq,        width, label='1/N',             color='#2a9d8f', alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(activos, rotation=30, ha='right', fontsize=9)
    ax.set_ylabel('Peso en la cartera')
    ax.set_title('Comparativa de Pesos - CVaR vs Markowitz vs 1/N',
                 fontsize=13, fontweight='bold', pad=15)
    ax.legend(fontsize=10)
    ax.axhline(0.30, color='red', linestyle='--', linewidth=1, alpha=0.5, label='Límite 30%')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_facecolor('#f8f9fa')
    plt.tight_layout()
    plt.savefig('C:/Users/pablo/TFG/graficos/pesos_carteras.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Gráfico guardado: pesos_carteras.png")


def guardar_datos_m5(w_cvar, w_markowitz, w_eq, activos, metricas):
    pd.DataFrame({
        'Activo':    activos,
        'CVaR':      w_cvar,
        'Markowitz': w_markowitz,
        '1/N':       w_eq
    }).set_index('Activo').to_csv('C:/Users/pablo/TFG/datos/pesos_carteras.csv')

    pd.DataFrame(metricas).T.to_csv('C:/Users/pablo/TFG/datos/metricas_carteras.csv')

    print("\nDatos guardados: pesos_carteras.csv y metricas_carteras.csv")



# MÓDULO 6: BACKTESTING CON VENTANA DESLIZANTE
# Sección 3.5 del TFG
# Simplificaciones documentadas:
#   1. Parámetros EVT y cópula fijos del in-sample (sin re-estimación diaria)
#   2. 1.000 escenarios Monte Carlo en lugar de 10.000 (coste computacional)
#   3. Parámetros GARCH fijos; volatilidad condicional actualizada diariamente
#      mediante recursión GARCH sobre la ventana deslizante de 750 días


VENTANA_EST     = 750
N_ESCENARIOS_BT = 1000
FECHA_BT_INICIO = '2021-01-01'


def actualizar_volatilidad_garch(params_garch, retornos_ventana):
    """
    Propaga la recursión GARCH (parámetros fijos) sobre la ventana para obtener sigma_{T+1}.
    Inicializa con la varianza incondicional omega/(1-alpha-gamma/2-beta).
    """
    omega   = params_garch['omega']
    alpha   = params_garch['alpha']
    gamma   = params_garch.get('gamma', 0.0)
    beta    = params_garch['beta']
    mu      = params_garch['mu']
    r       = retornos_ventana.values * 100
    persist = alpha + gamma / 2 + beta

    sigma2_t = omega / (1 - persist) if persist < 1.0 else np.var(r)
    for t in range(len(r)):
        eps      = r[t] - mu
        epsilon2 = eps ** 2
        ind      = 1.0 if eps < 0 else 0.0   # indicador leverage GJR
        sigma2_t = omega + (alpha + gamma * ind) * epsilon2 + beta * sigma2_t

    return np.sqrt(sigma2_t), mu


def backtesting(retornos, params_evt, rho_opt, nu_opt,
                tabla_garch, activos, alpha=0.95, w_max=0.30):
    """
    Backtesting out-of-sample con ventana deslizante de VENTANA_EST días.
    Para cada fecha t en el periodo de evaluación:
      1. Actualizar sigma_{t+1} mediante recursión GARCH con la ventana [t-750, t)
      2. Simular N_ESCENARIOS_BT escenarios (cópula t + inversa PIT + GARCH)
      3. Optimizar las tres carteras (CVaR, Markowitz, 1/N)
      4. Registrar pérdida real y predicciones VaR/CVaR
    Sección 3.5 del TFG.
    """
    
    print("MÓDULO 6: BACKTESTING CON VENTANA DESLIZANTE")
    print(f"Ventana de estimación: {VENTANA_EST} días")
    print(f"Periodo out-of-sample: {FECHA_BT_INICIO} - {retornos.index[-1].date()}")
    print(f"Escenarios Monte Carlo: {N_ESCENARIOS_BT}")
    

    idx_inicio = retornos.index.searchsorted(pd.Timestamp(FECHA_BT_INICIO))
    fechas_bt  = retornos.index[idx_inicio:]
    n_dias_bt  = len(fechas_bt)
    print(f"\nDías de evaluación: {n_dias_bt}")

    # Parámetros in-sample fijos para la recursión GARCH
    params_garch_fijos = {}
    for activo in activos:
        row = tabla_garch.loc[activo]
        params_garch_fijos[activo] = {
            'omega': row['omega'],
            'alpha': row['alpha'],
            'gamma': row['gamma'],
            'beta':  row['beta'],
            'mu':    row['mu']
        }

    perdidas_cvar      = []
    perdidas_markowitz = []
    perdidas_eq        = []
    cvar_predicho_cvar = []
    var_predicho_cvar  = []
    cvar_predicho_mkt  = []
    var_predicho_mkt   = []
    cvar_predicho_eq   = []
    var_predicho_eq    = []
    fechas_eval        = []
    d = len(activos)

    for i, fecha in enumerate(fechas_bt):
        idx_fecha          = retornos.index.get_loc(fecha)
        idx_inicio_ventana = max(0, idx_fecha - VENTANA_EST)
        ventana            = retornos.iloc[idx_inicio_ventana:idx_fecha]
        if len(ventana) < 100:
            continue

        # Actualizar sigma_{T+1} con parámetros GARCH fijos del in-sample
        sigma_T1 = {}
        mu_T1    = {}
        for activo in activos:
            sig, mu = actualizar_volatilidad_garch(
                params_garch_fijos[activo], ventana[activo]
            )
            sigma_T1[activo] = sig
            mu_T1[activo]    = mu

        # Simular escenarios de la cópula t-Student
        muestras_t = multivariate_t.rvs(
            loc=np.zeros(d), shape=rho_opt, df=nu_opt, size=N_ESCENARIOS_BT
        )
        U_sim = stats.t.cdf(muestras_t, df=nu_opt)

        # Inversa PIT vectorizada
        # z_emp se aproxima dividiendo los retornos de la ventana por sigma_{T+1}
        Z_sim = np.zeros((N_ESCENARIOS_BT, d))
        for j, activo in enumerate(activos):
            p     = params_evt[activo]
            z_emp = ventana[activo].values * 100 / (sigma_T1[activo] + 1e-8)
            Z_sim[:, j] = inversa_pit_hibrida_vec(
                U_sim[:, j], p['u'], p['xi'], p['beta'], p['n'], p['Nu'], z_emp
            )

        R_sim_bt = np.zeros((N_ESCENARIOS_BT, d))
        for j, activo in enumerate(activos):
            R_sim_bt[:, j] = (mu_T1[activo] + sigma_T1[activo] * Z_sim[:, j]) / 100

        # Optimizar las tres carteras
        w_cvar_bt = optimizar_cvar(R_sim_bt, activos, alpha=alpha, w_max=w_max)
        w_mkt_bt  = cartera_markowitz(ventana, activos, w_max=w_max)
        w_eq_bt   = np.ones(d) / d

        def _var_cvar(w):
            p_sim = -(R_sim_bt @ w)
            v = np.quantile(p_sim, alpha)
            c = p_sim[p_sim > v].mean()
            return v, c

        v_c, c_c = _var_cvar(w_cvar_bt)
        v_m, c_m = _var_cvar(w_mkt_bt)
        v_e, c_e = _var_cvar(w_eq_bt)

        cvar_predicho_cvar.append(c_c); var_predicho_cvar.append(v_c)
        cvar_predicho_mkt.append(c_m);  var_predicho_mkt.append(v_m)
        cvar_predicho_eq.append(c_e);   var_predicho_eq.append(v_e)

        r_real = retornos.loc[fecha, activos].values
        perdidas_cvar.append(-(r_real @ w_cvar_bt))
        perdidas_markowitz.append(-(r_real @ w_mkt_bt))
        perdidas_eq.append(-(r_real @ w_eq_bt))
        fechas_eval.append(fecha)

        if (i + 1) % 50 == 0:
            print(f"   Progreso: {i+1}/{n_dias_bt} días procesados...")

    print(f"   Completado: {len(fechas_eval)} días evaluados.")

    return (fechas_eval,
            np.array(perdidas_cvar), np.array(perdidas_markowitz), np.array(perdidas_eq),
            np.array(cvar_predicho_cvar), np.array(var_predicho_cvar),
            np.array(cvar_predicho_mkt),  np.array(var_predicho_mkt),
            np.array(cvar_predicho_eq),   np.array(var_predicho_eq))


def calcular_metricas_backtesting(perdidas, cvar_pred, var_pred, nombre, alpha=0.95):
    """
    Calcula métricas out-of-sample completas para una cartera:
      - VaR/CVaR realizados, tasa de excepciones
      - Test de Christoffersen (cobertura incondicional) - Ecuación (60) del TFG
      - Test de Acerbi-Szekely (ES backtest)             - Ecuación (61) del TFG
      - Retorno anual, Sharpe, Max Drawdown
    """
    var_real  = np.quantile(perdidas, alpha)
    cvar_real = perdidas[perdidas > var_real].mean()
    excepciones   = (perdidas > var_pred).astype(int)
    tasa_exc      = excepciones.mean()
    retornos_bt   = -perdidas
    retorno_anual = retornos_bt.mean() * 252
    vol_anual     = retornos_bt.std() * np.sqrt(252)
    sharpe        = retorno_anual / vol_anual if vol_anual > 0 else 0
    retornos_acum = np.cumprod(1 + retornos_bt)
    maximo_acum   = np.maximum.accumulate(retornos_acum)
    max_drawdown  = ((retornos_acum - maximo_acum) / maximo_acum).min()

    # Test de Christoffersen - LR de cobertura incondicional
    T, V  = len(excepciones), excepciones.sum()
    p     = 1 - alpha
    p_hat = V / T if T > 0 else p
    if 0 < p_hat < 1:
        LRuc    = -2 * np.log(((1 - p)**(T - V) * p**V) /
                              ((1 - p_hat)**(T - V) * p_hat**V))
        pval_cc = 1 - chi2.cdf(LRuc, df=1)
    else:
        LRuc, pval_cc = np.nan, np.nan

    # Test de Acerbi-Szekely - backtest del CVaR
    # Z = (1/[T*(1-alpha)]) * sum(L_t*I_t / CVaR_t) - 1
    # H0: Z = 0 (CVaR no sesgado). Z > 0 indica subestimación del riesgo.
    It   = (perdidas > var_pred).astype(float)
    Z_as = (1 / (T * (1 - alpha))) * np.sum(perdidas * It / (cvar_pred + 1e-10)) - 1

    print(f"\n{nombre}:")
    print(f"   VaR realizado {int(alpha*100)}%:      {var_real*100:.2f}%")
    print(f"   CVaR realizado {int(alpha*100)}%:     {cvar_real*100:.2f}%")
    print(f"   Tasa excepciones:         {tasa_exc:.4f}  (esperado: {1-alpha:.2f})")
    print(f"   Christoffersen p-val:     {pval_cc:.4f}")
    print(f"   Acerbi-Szekely Z:         {Z_as:.4f}  (esperado ~ 0)")
    print(f"   Retorno anual:            {retorno_anual*100:.2f}%")
    print(f"   Sharpe:                   {sharpe:.4f}")
    print(f"   Max Drawdown:             {max_drawdown*100:.2f}%")

    return {
        'VaR real':      round(var_real, 4),
        'CVaR real':     round(cvar_real, 4),
        'Tasa exc.':     round(tasa_exc, 4),
        'p-val CC':      round(pval_cc, 4) if not np.isnan(pval_cc) else np.nan,
        'Z Acerbi':      round(Z_as, 4),
        'Retorno anual': round(retorno_anual, 4),
        'Sharpe':        round(sharpe, 4),
        'Max Drawdown':  round(max_drawdown, 4)
    }


def grafico_backtesting(fechas, perdidas_cvar, perdidas_mkt, perdidas_eq,
                        cvar_pred_cvar, var_pred_cvar,
                        cvar_pred_mkt,  var_pred_mkt,
                        cvar_pred_eq,   var_pred_eq):
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    ax = axes[0]
    retornos_acum_cvar = np.cumprod(1 + (-perdidas_cvar)) * 100
    retornos_acum_mkt  = np.cumprod(1 + (-perdidas_mkt)) * 100
    retornos_acum_eq   = np.cumprod(1 + (-perdidas_eq)) * 100
    ax.plot(fechas, retornos_acum_cvar, color='#e63946', linewidth=1.5, label='CVaR-GARCH-EVT')
    ax.plot(fechas, retornos_acum_mkt,  color='#457b9d', linewidth=1.5, label='Markowitz')
    ax.plot(fechas, retornos_acum_eq,   color='#2a9d8f', linewidth=1.5, label='1/N')
    ax.axhline(100, color='black', linewidth=0.5, linestyle='--')
    anio_bt_ini = fechas[0].year
    anio_bt_fin = fechas[-1].year
    ax.set_title(f'Evolución Acumulada Out-of-Sample ({anio_bt_ini}-{anio_bt_fin})',
                 fontsize=12, fontweight='bold')
    ax.set_ylabel('Valor (Base 100)')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_facecolor('#f8f9fa')

    ax = axes[1]
    ax.plot(fechas, perdidas_cvar * 100,  color='#e63946', linewidth=0.6,
            alpha=0.7, label='Pérdida real CVaR')
    ax.plot(fechas, cvar_pred_cvar * 100, color='black',   linewidth=1.2,
            linestyle='--', label='CVaR predicho 95%')
    ax.plot(fechas, var_pred_cvar * 100,  color='grey',    linewidth=0.8,
            linestyle=':', label='VaR predicho 95%')
    excepciones_idx = np.where(perdidas_cvar > var_pred_cvar)[0]
    fechas_exc   = [fechas[i] for i in excepciones_idx]
    perdidas_exc = perdidas_cvar[excepciones_idx] * 100
    ax.scatter(fechas_exc, perdidas_exc, color='red', s=15, zorder=5,
               label=f'Excepciones ({len(excepciones_idx)})')
    ax.set_title('Pérdidas Diarias vs CVaR Predicho (CVaR-GARCH-EVT)',
                 fontsize=12, fontweight='bold')
    ax.set_ylabel('Pérdida diaria (%)')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_facecolor('#f8f9fa')

    plt.tight_layout()
    plt.savefig('C:/Users/pablo/TFG/graficos/backtesting.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Gráfico guardado: backtesting.png")


def guardar_datos_m6(fechas, perdidas_cvar, perdidas_mkt, perdidas_eq,
                     cvar_pred_cvar, var_pred_cvar,
                     cvar_pred_mkt,  var_pred_mkt,
                     cvar_pred_eq,   var_pred_eq,
                     metricas_bt):
    pd.DataFrame({
        'Fecha':               fechas,
        'Perdida_CVaR':        perdidas_cvar,
        'Perdida_Mkt':         perdidas_mkt,
        'Perdida_1N':          perdidas_eq,
        'CVaR_pred_CVaR':      cvar_pred_cvar,
        'VaR_pred_CVaR':       var_pred_cvar,
        'CVaR_pred_Markowitz': cvar_pred_mkt,
        'VaR_pred_Markowitz':  var_pred_mkt,
        'CVaR_pred_1N':        cvar_pred_eq,
        'VaR_pred_1N':         var_pred_eq,
    }).set_index('Fecha').to_csv('C:/Users/pablo/TFG/datos/backtesting_perdidas.csv')

    pd.DataFrame(metricas_bt).T.to_csv('C:/Users/pablo/TFG/datos/backtesting_metricas.csv')
    print("\nDatos guardados: backtesting_perdidas.csv y backtesting_metricas.csv")



# EJECUCIÓN PRINCIPAL


if __name__ == '__main__':

    np.random.seed(42)

    os.makedirs('C:/Users/pablo/TFG/datos',    exist_ok=True)
    os.makedirs('C:/Users/pablo/TFG/graficos', exist_ok=True)

    
    # MÓDULO 1 - Descarga y preparación de datos
    
    
    precios, retornos = descargar_datos(TICKERS, FECHA_INICIO, FECHA_FIN)

    # Separación estricta entrenamiento / backtesting (sin data leakage)
    retornos_train = retornos[retornos.index <= pd.Timestamp(FECHA_TRAIN_FIN)]
    n_bt = retornos[retornos.index >= pd.Timestamp(FECHA_BT_INICIO)].shape[0]

    print(f"\nEntrenamiento: {retornos_train.shape[0]} obs "
          f"({retornos_train.index[0].date()} - {retornos_train.index[-1].date()})")
    print(f"Backtesting:   {n_bt} obs ({FECHA_BT_INICIO} - {retornos.index[-1].date()})")

    estadisticas_descriptivas(retornos_train)
    grafico_precios_normalizados(precios)
    grafico_retornos(retornos_train)
    grafico_distribucion_vs_normal(retornos_train)
    grafico_correlacion(retornos_train)
    guardar_datos_m1(precios, retornos)

    
    # MÓDULO 2 - GARCH/GJR-GARCH (solo datos de entrenamiento)
    
    garch_resultados, residuos, volatilidades, tabla_garch = estimar_garch(retornos_train)
    grafico_volatilidad_condicional(volatilidades)
    grafico_residuos(residuos)
    grafico_distribucion_residuos(residuos)
    guardar_datos_m2(residuos, volatilidades, tabla_garch)

    
    # MÓDULO 3 - EVT-POT (solo datos de entrenamiento)
    
    tabla_evt, params_evt = estimar_evt(residuos, garch_resultados, retornos_train)
    grafico_mep(residuos)
    grafico_qqplot_gpd(residuos, params_evt)
    guardar_datos_m3(tabla_evt, params_evt)

    
    # MÓDULO 4 - Cópula t-Student (solo datos de entrenamiento)
    
    U       = calcular_pit(residuos, params_evt)
    tau_mat = tau_kendall_matriz(U)
    nu_opt, rho_opt, loglik = estimar_copula_t(U, tau_mat)

    activos  = list(residuos.columns)
    d        = len(activos)
    n_params = 1 + d * (d - 1) // 2   # nu + d*(d-1)/2 correlaciones off-diagonal
    aic, bic = calcular_aic_bic(loglik, n_params, len(U))

    print(f"\n   AIC = {aic:.4f}")
    print(f"   BIC = {bic:.4f}")

    df_validacion = validar_copula(U, rho_opt, nu_opt, activos)
    grafico_tau_kendall(tau_mat)
    grafico_rho_copula(rho_opt, activos)
    guardar_datos_m4(U, tau_mat, rho_opt, nu_opt, aic, bic, activos)

    
    # MÓDULO 5 - Simulación Monte Carlo + optimización CVaR (in-sample)
    
    R_sim, activos = simular_escenarios(nu_opt, rho_opt, params_evt,
                                        residuos, garch_resultados,
                                        n_escenarios=10000)

    print("\nPaso 4: Optimizando carteras...")

    w_cvar      = optimizar_cvar(R_sim, activos, alpha=ALPHA_CVAR, w_max=0.30)
    print("   Cartera CVaR optimizada.")

    w_markowitz = cartera_markowitz(retornos_train, activos, w_max=0.30)
    print("   Cartera Markowitz clásico optimizada.")

    w_eq = np.ones(d) / d
    print("   Cartera 1/N calculada.")

    # Métricas in-sample sobre retornos históricos reales
    R_hist = retornos_train[activos].values

    metricas = {
        'CVaR-GARCH-EVT': calcular_metricas_cartera(w_cvar,      R_hist, ALPHA_CVAR),
        'Markowitz':       calcular_metricas_cartera(w_markowitz, R_hist, ALPHA_CVAR),
        '1/N':             calcular_metricas_cartera(w_eq,        R_hist, ALPHA_CVAR),
    }

    
    print("TABLA COMPARATIVA DE CARTERAS (in-sample)")
    
    print(pd.DataFrame(metricas).T.round(4).to_string())

    print("\nPesos óptimos CVaR-GARCH-EVT:")
    for a, w in zip(activos, w_cvar):
        print(f"   {a}: {w:.4f}  ({w*100:.1f}%)")

    print("\nPesos óptimos Markowitz:")
    for a, w in zip(activos, w_markowitz):
        print(f"   {a}: {w:.4f}  ({w*100:.1f}%)")

    grafico_pesos(w_cvar, w_markowitz, w_eq, activos)
    guardar_datos_m5(w_cvar, w_markowitz, w_eq, activos, metricas)

    
    # MÓDULO 6 - Backtesting out-of-sample
    
    (fechas_bt,
     perdidas_cvar, perdidas_mkt, perdidas_eq,
     cvar_pred_cvar, var_pred_cvar,
     cvar_pred_mkt,  var_pred_mkt,
     cvar_pred_eq,   var_pred_eq) = backtesting(
        retornos, params_evt, rho_opt, nu_opt,
        tabla_garch, activos, alpha=ALPHA_CVAR, w_max=0.30
    )

    
    print(f"MÉTRICAS BACKTESTING OUT-OF-SAMPLE ({FECHA_BT_INICIO[:4]}-{FECHA_FIN[:4]})")
    

    metricas_bt = {
        'CVaR-GARCH-EVT': calcular_metricas_backtesting(
            perdidas_cvar, cvar_pred_cvar, var_pred_cvar, 'CVaR-GARCH-EVT', ALPHA_CVAR),
        'Markowitz': calcular_metricas_backtesting(
            perdidas_mkt,  cvar_pred_mkt,  var_pred_mkt,  'Markowitz',      ALPHA_CVAR),
        '1/N': calcular_metricas_backtesting(
            perdidas_eq,   cvar_pred_eq,   var_pred_eq,   '1/N',            ALPHA_CVAR),
    }

    grafico_backtesting(fechas_bt, perdidas_cvar, perdidas_mkt, perdidas_eq,
                        cvar_pred_cvar, var_pred_cvar,
                        cvar_pred_mkt,  var_pred_mkt,
                        cvar_pred_eq,   var_pred_eq)
    guardar_datos_m6(fechas_bt, perdidas_cvar, perdidas_mkt, perdidas_eq,
                     cvar_pred_cvar, var_pred_cvar,
                     cvar_pred_mkt,  var_pred_mkt,
                     cvar_pred_eq,   var_pred_eq,
                     metricas_bt)

    
    