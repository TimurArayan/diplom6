import numpy as np
import matplotlib.pyplot as plt
from math import pi, sqrt
import os
import time
from scipy.optimize import fsolve, newton
from scipy.interpolate import CubicSpline
from circulatory_system import CirculatorySystem
from scipy import optimize
import matplotlib.animation as animation


######################
# --- Параметры --- #
######################

# Segment 1 (Alastruey Table 1) — Ascending aorta
# Table values:
L_cm = 9.1               # length in cm
Rin_mm = 0.9         # Rin in mm (Rin -> Rout are equal here)
c_in = 10.0               # wave speed (m/s) at inlet (c_in = c_out)


# Conversions to SI
L = L_cm * 1e-2          # m
R = Rin_mm * 1e-3        # m
A0 = np.pi * R**2      # m^2

Q_mean = 0.2e-6

### Параметры крови
rho = 1060.0    # плотность крови
Pext = 0.0  # внешнее давление

beta = 2.0 * rho * c_in**2 / np.sqrt(A0)  # Pa·m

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


### Параметры Виндкесселя
Peripheral_resistance = 474.2      # mmHg·s/mL
Peripheral_compliance = 0.37  # ×10⁻² mL/mmHg

Peripheral_resistance_SI = 474.2 * 1.33322e8  # Па·с/м³
Peripheral_compliance_SI = 0.37 * 1e-2 * 7.5006e-9  # м³/Па

R_total = Peripheral_resistance_SI  # Pa·s/m³

Z0 = rho * c_in / A0  # характеристический импеданс
R1 = Z0  # R1 обычно равен характеристическому импедансу
R2 = R_total - R1

C = Peripheral_compliance_SI  # СИ


P_out_venous = 0  

def Pin_benchmark(t):
    return CirculatorySystem(heart_rate = 75, systolic_pressure = 104, diastolic_pressure = 76.6, mu = mu, beta = beta
        ).arterial_pressure_graph(t) * 133.322



newton_blood = True
if newton_blood:
    KR = 8.0 * np.pi * mu / rho
else:
    KR = 8.0 * np.pi * mu / rho
##############################
# --- Физические функции --- #
##############################


def P_of_A(A):
    return Pext + beta * (np.sqrt(np.maximum(A, 1e-16)) - np.sqrt(A0))

def wave_speed_state(A, Q):
    A_safe = np.maximum(A, 1e-16)
    u = Q / A_safe
    c = np.sqrt((beta / (2 * rho)) * np.sqrt(A_safe))
    return u, c

def U_to_W(A, Q):
    u, c = wave_speed_state(A, Q)
    return u + 4 * c, u -4 * c

def W_to_U(W1,W2):
    u = (W1 + W2) / 2.0
    c = (W1 - W2) / 8.0
    c_safe = np.maximum(c, 0)
    A = ((c_safe ** 2 * 2 * rho) / beta) ** 2
    Q = A * u
    return A, Q


#############################
# --- Граничные условия --- #
#############################


def inlet_BC_moc(U_internal, Pin, A_guess):
    A_int = max(U_internal[0], 1e-12)
    Q_int = U_internal[1]

    
    u_int, c_int = wave_speed_state(A_int, Q_int)
    W2_inside = u_int - 4.0 * c_int

  
    def eq(A_arr):
        A_val = max(A_arr[0], 1e-12)
        return P_of_A(A_val) - Pin

    try:
        A_left = fsolve(eq, [A_guess], xtol=1e-12, maxfev=40)[0]
    except:
        A_left = A_int

    A_left = max(A_left, 1e-12)

   
    _, c_new = wave_speed_state(A_left, 0.0)
    u_new = W2_inside + 4.0 * c_new
    Q_left = A_left * u_new

    return np.array([A_left, Q_left])



def outlet_BC_wk_moc(U_internal, Pc_old, dt, A_guess):

    A_int = max(U_internal[0], 1e-12)
    Q_int = U_internal[1]
   
    u_int, c_int = wave_speed_state(A_int, Q_int)
    W1_inside = u_int + 4.0 * c_int

    Pc_new = Pc_old + dt * (Q_int - (Pc_old - P_out_venous)/R2) / C

    

    def F(A_arr):
        A_val = max(A_arr[0], 1e-12)

        _, cA = wave_speed_state(A_val, 0.0)
        uA = W1_inside - 4.0 * cA
        QA = A_val * uA

        return P_of_A(A_val) - (Pc_new + R1 * QA)


    try:
        A_out = fsolve(F, [A_guess], xtol=1e-12, maxfev=100)[0]
    except:
        A_out = A_int

    A_out = max(A_out, 1e-12)

  
    _, c_out = wave_speed_state(A_out, 0.0)
    u_out = W1_inside - 4.0 * c_out
    Q_out = A_out * u_out

    return np.array([A_out, Q_out]), Pc_new




#############################
# --- Начальное условие --- #
#############################

def compute_consistent_initial(x_arr, Q_guess=Q_mean, Pin0=None, Q_given=0.2e-6):

    xx_arr = np.asarray(x_arr)
    orig_shape = xx_arr.shape
    x_flat = xx_arr.flatten()
    n = x_flat.size

    def reshape_field(v):
        return v.reshape(orig_shape)

    
    if Pin0 is None:
        Pin0 = Pin_benchmark(0.0)

   
    def A_from_P(P):
        return (np.sqrt(A0) + (P - Pext) / beta) ** 2

    
    def integrate_pressure_for_Q(Q):
        P = np.empty(n, dtype=float)
        P[0] = Pin0
        dx = np.diff(x_flat)

        if n == 1:
            return P, P[-1]

        for i in range(1, n):
            P_prev = P[i - 1]
            A_loc = A_from_P(P_prev)
            denom = max(A_loc**2, 1e-24)
            dPdx = rho * (-KR * Q / denom + 9.81 * np.sin(theta))
            P[i] = P_prev + dPdx * dx[i - 1]

        return P, P[-1]

    
    if Q_given is not None:
        Q = float(Q_given)
        P_field, P_end = integrate_pressure_for_Q(Q)
        Pc = 0.5 * ((P_out_venous + Q * R2) + (P_end - R1 * Q))

        A_field = reshape_field(A_from_P(P_field))
        Q_field = reshape_field(np.full(n, Q, dtype=float))

        print(np.mean(P_of_A(A_field)/133.322))
        print(Q_field[0])

        return A_field, Q_field, P_field, float(Pc)


    def residuals(vars):
        Q_trial, Pc_trial = vars
     
        F1 = Q_trial - (Pc_trial - P_out_venous) / max(R2, 1e-16)
        
        P_field, P_end = integrate_pressure_for_Q(Q_trial)
        F2 = P_end - (Pc_trial + R1 * Q_trial)
        return np.array([F1, F2], dtype=float)

  
    A_mean = max(A0, 1e-16)
    R_eff_guess = R1 + R2 + rho * KR * L / (A_mean**2)
    #Q_guess = (Pin0 + rho * 9.81 * np.sin(theta) * L) / R_eff_guess
    if Q_guess <= 0 or not np.isfinite(Q_guess):
        Q_guess = max(1e-8, abs(Pin0) / max(R_eff_guess, 1e-12))
    Pc_guess = Pin0 + R1 * Q_guess

   
    try:
        sol = optimize.root(
            residuals,
            x0=np.array([Q_guess, Pc_guess]),
            tol=1e-12,
            options={'maxfev': 200, 'xtol': 1e-12}
        )

        if not sol.success:
            sol = optimize.root(
                residuals,
                x0=np.array([Q_guess, Pc_guess]),
                method='hybr',
                tol=1e-10
            )
    except Exception:
        sol = None

   
    if sol is None or not sol.success:
        Q = Q_guess
        for it in range(40):
            P_field, P_end = integrate_pressure_for_Q(Q)
            Pc = P_end - R1 * Q
            Q_new = (Pc - P_out_venous) / max(R2, 1e-16)

            if abs(Q_new - Q) / (abs(Q_new) + 1e-18) < 1e-8:
                Q = Q_new
                break

            Q = 0.6 * Q + 0.4 * Q_new

        P_field, P_end = integrate_pressure_for_Q(Q)
        Pc = P_end - R1 * Q

    else:
        Q, Pc = float(sol.x[0]), float(sol.x[1])
        P_field, P_end = integrate_pressure_for_Q(Q)

  
    A_field_flat = A_from_P(P_field)
    A_field_flat = np.maximum(A_field_flat, 1e-12)
    Q_field_flat = np.full(n, Q, dtype=float)

    A_field = reshape_field(A_field_flat)
    Q_field = reshape_field(Q_field_flat)

    print(np.mean(P_of_A(A_field)/133.322))
    print(Q_field[0])
    #exit()
    return A_field, Q_field, P_field, float(Pc)



####################
# --- решаель --- #
####################
Nx = 800
x = np.linspace(0, L, Nx)
dx = x[1] - x[0]

t_end = 2.4
CFL = 1

def run_simulation_moc(newton_blood):
    Pin0 = Pin_benchmark(0.0)
    Q_mean = 0.2e-6
    A_ic, Q_ic, P_ic, Pc = compute_consistent_initial(x, Pin0=Pin0, Q_given=None)
    

    U = np.zeros((2, Nx))
    U[0, :] = A_ic
    U[1, :] = Q_ic

    history = {'t': [], 'U': []}
    t_start = time.time()

    t = 0
    step = 0
    while t < t_end:
        u_curr, c_curr = wave_speed_state(U[0, :], U[1, :])
        smax = np.max(np.abs(u_curr) + c_curr)
        dt = CFL * dx / smax
        if t + dt > t_end:
            dt = t_end - t

        W1_old, W2_old = U_to_W(U[0, :], U[1, :])
        x_dep1 = x - (u_curr + c_curr) * dt
        x_dep2 = x - (u_curr - c_curr) * dt
    
        W1_interp = np.interp(x_dep1, x, W1_old)
        W2_interp = np.interp(x_dep2, x, W2_old)

        A_new, Q_new = W_to_U(W1_interp, W2_interp)
        U_temp = np.vstack([A_new, Q_new])

        Pin_val = Pin_benchmark(t)
        U_temp[:, 0] = inlet_BC_moc(U_temp[:, 1], Pin_val, U_temp[0, 0])
        U_temp[:, -1], Pc = outlet_BC_wk_moc(U_temp[:, -2], Pc, dt, U_temp[0, -1])

        if newton_blood:
            U_temp[1, :] = (U_temp[1, :] + dt * A_new * 9.81 * np.sin(theta)) / (1 + dt * KR / np.maximum(A_new, 1e-12))
        else:
            mu_eff = effective_viscosity(A_new, Q_new)
            KR_eff = 8.0 * np.pi * mu_eff / rho
            U_temp[1, :] = (U_temp[1, :] + dt * A_new * 9.81 * np.sin(theta)) / (1 + dt * KR_eff / np.maximum(A_new, 1e-12))

        U = U_temp
        t += dt
        if step % 10 == 0:
            history['t'].append(t)
            history['U'].append(U.copy())
        step += 1

        if int(t / dt) % 500 == 0:
            print(f"t = {t:.4f} s, {U[1,0]}, {U[1,Nx//2]}, {U[1,-1]}")


    # -----------------------------
    # ВЫЧИСЛЕНИЕ Q_mean И P_mean ПО ВХОДУ
    # -----------------------------
    times = np.array(history['t'])

    # поток на входе
    Q_inlet = np.array([U_state[1, 0] for U_state in history['U']])

    # давление на входе (использую твой закон P = P_ext + beta*(sqrt(A)-sqrt(A0)))
    A_inlet = np.array([U_state[0, 0] for U_state in history['U']])
    P_inlet = Pext + beta * (np.sqrt(A_inlet) - np.sqrt(A0))

    # средняя площадь за всё время
    A_mean = np.trapz(A_inlet, times) / times[-1]

    # средний поток за всё время
    Q_mean = np.trapz(Q_inlet, times) / times[-1]

    # среднее давление за всё время
    P_mean = np.trapz(P_inlet, times) / times[-1]

    print(f"\nСредняя площадь  A_mean = {A_mean:.6f} m^2")
    print(f"\nСредний поток  Q_mean = {Q_mean:.6f} m^3/s  ({Q_mean*1e6:.3f} ml/s)")
    print(f"Среднее давление P_mean = {P_mean/133.322:.3f} mmHg")
    print(f"Симуляция MoC завершена за {time.time() - t_start:.2f}s")

    return history




def plot_results(history):
    # Константы для преобразования единиц
    PA_TO_MMHG = 1 / 133.322  # Па -> мм рт.ст.
    M3S_TO_MLS = 1e6          # м³/с -> мл/с
    M_TO_MM = 1000            # метры -> миллиметры
    M_TO_MICROM = 1e6         # метры -> микрометры

    times = np.array(history['t'])
    # Удаляем маску, чтобы использовать все временные шаги
    # mask = times >= (t_end - T_cycle) # <-- Эта строка будет удалена или закомментирована
    t_plot = times # Используем все времена
    sort_idx = np.argsort(t_plot)
    t_plot = t_plot[sort_idx]
    U_frames = np.array(history['U'])[sort_idx] # Используем все фреймы

    # Преобразование давлений в мм рт.ст.
    P_mid = P_of_A(U_frames[:, 0, Nx // 2]) * PA_TO_MMHG
    P_in = P_of_A(U_frames[:, 0, 0]) * PA_TO_MMHG
    P_out = P_of_A(U_frames[:, 0, -1]) * PA_TO_MMHG
    delta_P = (P_in - P_out)
    
    # Преобразование расхода в мл/с
    Q_mid = U_frames[:, 1, Nx // 2] * M3S_TO_MLS
    
    # Преобразование радиусов в миллиметры
    r_mid_m = np.sqrt(U_frames[:, 0, Nx // 2] / pi)
    r_min_m = np.min(r_mid_m)
    delta_r = (r_mid_m - r_min_m) * M_TO_MM

    fig, axs = plt.subplots(2, 2, figsize=(13, 11.8))
    fig.suptitle("MOC", fontsize=16)

    # График (a) - давление на входе в мм рт.ст.
    axs[0, 0].plot(t_plot, P_in, color='red', label='in')
    axs[0, 0].plot(t_plot, P_mid, color='green', label='mid')
    axs[0, 0].plot(t_plot, P_out, color='blue', label='out')
    axs[0, 0].set_title("(a) Inlet Pressure")
    axs[0, 0].set_ylabel("P (мм рт.ст.)")
    axs[0, 0].set_xlim(0, 2.4)
    axs[0, 0].legend()
    axs[0, 0].grid(True)
    #axs[0, 0].set_ylim(75, 135)
   

    # График (b) - разность давлений в мм рт.ст.
    axs[0, 1].plot(t_plot, delta_P)
    axs[0, 1].set_title("(b) Pressure Difference (Inlet - Outlet)")
    axs[0, 1].set_ylabel("ΔP (мм рт.ст.)")
    axs[0, 1].grid(True)
    axs[0, 1].set_xlim(0, 2.4)
    #axs[0, 1].set_ylim(-16, 6)
   

    # График (c) - расход в средней точке в мл/с
    axs[1, 0].plot(t_plot, Q_mid)
    axs[1, 0].set_title("(c) Flow at Midpoint")
    axs[1, 0].set_ylabel("Q (мл/с)")
    axs[1, 0].grid(True)
    axs[1, 0].set_xlim(0, 2.4)
    #axs[1, 0].set_ylim(0, 16)
    

    # График (d) - изменение радиуса в миллиметрах
    axs[1, 1].plot(t_plot, delta_r)
    axs[1, 1].set_title("(d) Radius Change at Midpoint")
    axs[1, 1].set_ylabel("Δr (мм)")
    axs[1, 1].grid(True)
    axs[1, 1].set_xlim(0, 2.4)
    #axs[1, 1].set_ylim(0, 0.14)
   

    for ax in axs.flat:
        ax.set_xlabel("t (с)")
        ax.set_xlim(0, t_end)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    #plt.savefig("situation2_notnewton.png")
    plt.show()


from matplotlib.animation import FuncAnimation, FFMpegWriter
def animate_space(history, save=True, frame_step=50):
    print(f"Preparing animation (using every {frame_step}-th frame)...")

    PA_TO_MMHG = 1 / 133.322
    M3S_TO_MLS = 1e6
    M_TO_MM = 1000

    times = np.array(history['t'])
    U_frames = np.array(history['U'])  # shape (Nt, 2, Nx)

    # уменьшаем количество кадров
    frames = np.arange(0, len(times), frame_step)

    fig, axs = plt.subplots(3, 1, figsize=(10, 10))
    axP, axQ, axR = axs

    lineP, = axP.plot([], [], lw=2)
    lineQ, = axQ.plot([], [], lw=2)
    lineR, = axR.plot([], [], lw=2)

    axP.set_ylabel("P(x), мм рт.ст.")
    axQ.set_ylabel("Q(x), мл/с")
    axR.set_ylabel("r(x), мм")

    for ax in axs:
        ax.set_xlim(x[0], x[-1])
        ax.grid(True)

    allP = P_of_A(U_frames[:, 0, :]) * PA_TO_MMHG
    allQ = U_frames[:, 1, :] * M3S_TO_MLS
    allR = np.sqrt(U_frames[:, 0, :] / pi) * M_TO_MM

    axP.set_ylim(allP.min()*0.95, allP.max()*1.05)
    axQ.set_ylim(allQ.min()*0.95, allQ.max()*1.05)
    axR.set_ylim(allR.min()*0.95, allR.max()*1.05)

    title = fig.suptitle("")

    def update(frame):
        Ux = U_frames[frame]
        A = Ux[0]
        Q = Ux[1]

        P_x = P_of_A(A) * PA_TO_MMHG
        Q_x = Q * M3S_TO_MLS
        r_x = np.sqrt(A / pi) * M_TO_MM

        lineP.set_data(x, P_x)
        lineQ.set_data(x, Q_x)
        lineR.set_data(x, r_x)

        title.set_text(f"t = {times[frame]:.3f} s")

        return lineP, lineQ, lineR, title

    anim = FuncAnimation(fig, update, frames=frames, interval=30, blit=False)

    if save:
        print("Saving MP4 (via ffmpeg)...")
        anim.save("moc_notnewton.mp4",
                  writer="ffmpeg",
                  fps=20,
                  dpi=150)
        print("MP4 saved.")

    plt.show()







# ------------------ запуск ------------------
if __name__ == "__main__":
    hist = run_simulation_moc(newton_blood=newton_blood)
    plot_results(hist)
    #plot_results_x(hist, T_cycle)
    #animate_space(hist, save=True)
    print("Done.")
