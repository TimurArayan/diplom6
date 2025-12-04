import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from circulatory_system import CirculatorySystem



######################
# --- Параметры --- #
######################

# Segment 1 (Alastruey Table 1) — Ascending aorta
# Table values:
L = 9.1e-2               # length in cm
c_in = 10.0               # wave speed (m/s) at inlet (c_in = c_out)

Q0 = 1.8564996900835465e-07
A_const = 0.000003


### Параметры крови
rho = 1060.0    # плотность крови
Pext = 0.0  # внешнее давление

beta = 2.0 * rho * c_in**2 / np.sqrt(A_const)  # Pa·m

# Угол
theta = 0.0

# В случеае ньютоновской крови
mu = 3.5e-3 

# В случеае неньютоновской крови
mu0 = 0.56
mu_inf = 0.0345
lam = 1.902
a_cy = 1.25
n_cy = 0.22
def effective_viscosity(A, Q):
    A_safe = np.maximum(A, 1e-16)
    r = np.sqrt(A_safe / np.pi)
    gamma_dot = 4 * np.abs(Q) / (np.pi * r**3 + 1e-16)
    return mu_inf + (mu0 - mu_inf) * (1 + (lam * gamma_dot)**a_cy)**((n_cy - 1)/a_cy)

#
newton_blood = True
if newton_blood:
    KR = 8.0 * np.pi * mu / rho
else:
    KR = 8.0 * np.pi * mu / rho




### Параметры Виндкесселя
Peripheral_resistance = 474.2     
Peripheral_compliance = 0.37  
Peripheral_resistance_SI = 474.2 * 1.33322e8  
Peripheral_compliance_SI = 0.37 * 1e-2 * 7.5006e-9  
R_total = Peripheral_resistance_SI  
Z0 = rho * c_in / A_const  
R1 = Z0  
R2 = R_total - R1
C = Peripheral_compliance_SI 
P_out_venous = 0     







CS = CirculatorySystem(heart_rate=75, systolic_pressure=104, diastolic_pressure=76.6, mu=mu, beta=beta)

def Pin(t):
    return CS.arterial_pressure_graph(t) * 133.322   # мм рт ст → Па

Pin_vec = np.vectorize(Pin)



def ode_rhs(t, y):
    P_C = y[0]

    Q_in  = (Pin(t) - P_C) / R1
    Q_out = (P_C - P_out_venous) / R2

    dPdt = (Q_in - Q_out) / C
    return [dPdt]


P_C0 = Pin(0)
y0 = [P_C0]



sol = solve_ivp(
    ode_rhs, (0, 2.4), y0,
    max_step=1e-4,
    dense_output=True
)

t   = sol.t
P_C = sol.y[0]

Q_t = (Pin_vec(t) - P_C) / R1


# ------------------------------------------------------------
R_const = np.sqrt(A_const / np.pi)
R_tube = (8 * mu * L) / (np.pi * R_const**4)

P_in  = Pin_vec(t)
P_mid = P_in - 0.5 * R_tube * Q_t
P_out = P_in - R_tube * Q_t

to_mmHg = lambda P: P / 133.322

P_in_mm  = to_mmHg(P_in)
P_mid_mm = to_mmHg(P_mid)
P_out_mm = to_mmHg(P_out)



fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)

# График давления
ax1.plot(t, P_in_mm, label='P_in (0 м)')
ax1.plot(t, P_mid_mm, label='P_mid (L/2)')
ax1.plot(t, P_out_mm, label='P_out (L)')
ax1.set_xlabel('t (s)')
ax1.set_ylabel('Pressure (mmHg)')
ax1.set_title('Pressure at three points of the vessel')
ax1.legend()
ax1.grid(True)
ax1.set_xlim(0,2.4)


# График расхода
ax2.plot(t, Q_t, lw=1)
ax2.set_xlabel('t (s)')
ax2.set_ylabel('Q (m³/s)')
ax2.set_title('Flow rate Q(t)')
ax2.grid(True)
ax2.set_xlim(0,2.4)
plt.savefig('ode.png', dpi=150)
plt.show()

exit()

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

def animate_pressure_and_flow(t, P_in, Q_t, R_tube, L, save=False, frame_step=5):

    Nx = 200
    x = np.linspace(0, L, Nx)
    PA_TO_MMHG = 1/133.322
    M3_TO_ML = 1e6   # m³/s → ml/s

    # --------------------------------------------------
    # Фигура с двумя графиками
    # --------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10,8), sharex=True)

    # Линии
    line_P, = ax1.plot([], [], lw=2, color='tab:red')
    line_Q, = ax2.plot([], [], lw=2, color='tab:blue')

    # --------------------------------------------------
    # 1) Pressure axes setup
    # --------------------------------------------------
    P_min = (P_in - np.abs(R_tube * Q_t)).min()
    P_max = P_in.max()

    ax1.set_xlim(0, L)
    ax1.set_ylim(PA_TO_MMHG * P_min, PA_TO_MMHG * (P_max + 5))
    ax1.set_ylabel("Pressure (mmHg)")
    ax1.set_title("Pressure along vessel")
    ax1.grid(True)

    # --------------------------------------------------
    # 2) Flow axes setup
    # --------------------------------------------------
    Q_min = Q_t.min() * M3_TO_ML
    Q_max = Q_t.max() * M3_TO_ML

    ax2.set_xlim(0, L)
    ax2.set_ylim(Q_min * 0.95, Q_max * 1.05)
    ax2.set_xlabel("x (m)")
    ax2.set_ylabel("Flow (ml/s)")
    ax2.set_title("Flow along vessel")
    ax2.grid(True)

    # общий TITLE
    main_title = fig.suptitle("")

    frames = np.arange(0, len(t), frame_step)

    # --------------------------------------------------
    # UPDATE FUNCTION
    # --------------------------------------------------
    def update(frame):
        Pin_f = P_in[frame]
        Qf    = Q_t[frame]

        # Давление вдоль сосуда
        P_x = Pin_f - (x/L) * R_tube * Qf
        P_x_mmHg = P_x * PA_TO_MMHG

        # Расход вдоль сосуда
        Q_x = np.full_like(x, Qf * M3_TO_ML)

        line_P.set_data(x, P_x_mmHg)
        line_Q.set_data(x, Q_x)

        main_title.set_text(f"t = {t[frame]:.3f} s")

        return line_P, line_Q, main_title

    anim = FuncAnimation(fig, update, frames=frames, interval=40)

    if save:
        anim.save("pressure_flow_animation.mp4", writer="ffmpeg", fps=25, dpi=150)

    plt.show()




animate_pressure_and_flow(t, P_in, Q_t, R_tube, L)
