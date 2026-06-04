import os
import csv
import random
import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict

import pygame
from sklearn import base
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

# Opcional: para graficar los datos en 2D y 3D
import matplotlib
# Configuramos backend para ventanas interactivas (TkAgg funciona en la mayoría de sistemas)
try:
    matplotlib.use("TkAgg")
except Exception:
    try:
        matplotlib.use("Qt5Agg")
    except Exception:
        pass  # Usa el backend por defecto
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401, necesario para activar 3D en matplotlib

# Activamos modo interactivo para que las ventanas no bloqueen el juego
plt.ion()


# Ventana base y factor de escala
BASE_W, BASE_H = 1080, 720
WINDOW_FRACTION = 0.97
EXTRA_SCALE = 1.1


@dataclass
class Sample:
    velocidad_bala: float
    distancia: float
    altura_bala: float   
    accion: int  # 0 = quieto, 1 = agacharse, 2 = salto


class Juego:
    def __init__(self) -> None:
        pygame.init()
       
        # Ventana fija (sin redimensionamiento automático) para evitar
        # problemas en pantallas muy grandes / 2K / 4K.
        self._flags = 0
        self._fullscreen = False

        # Tamaño fijo de ventana
        start_w = BASE_W
        start_h = BASE_H
        self.pantalla = pygame.display.set_mode((start_w, start_h), self._flags)
        pygame.display.set_caption("Juego: Bala + acciones (quieto/salto/agacharse) + MLP")

        # Colores
        self.BLANCO = (255, 255, 255)
        self.NEGRO = (0, 0, 0)
        self.GRIS = (200, 200, 200)
        self.AMARILLO = (255, 220, 120)
        self.VERDE = (100, 200, 100)

        # Estado global
        self.corriendo = True
        self.modo_auto = False

        # Datos / modelo
        self.datos_modelo: List[Sample] = []
        self.modelo: Optional[MLPClassifier] = None
        self.scaler: Optional[StandardScaler] = None
        self.modelo_entrenado = False
        # Caso especial: cuando solo hay una clase en los datos
        # (0 = siempre quieto, 1 = siempre agachado, 2 = siempre salta).
        self.clase_unica: Optional[int] = None
        # Debug / info del modelo en tiempo real
        self.ultima_accion_proba: Optional[Dict[int, float]] = None

        # Parámetros de decisión
        self.decision_window = 500
        self.decision_record_every = 3
        self._decision_frame_counter = 0

        # Geometría / física (se rellenan en _apply_resolution)
        self.w, self.h = start_w, start_h
        self.scale = 1.0
        self.margin = 50
        self.ground_y = self.h - 150
        
        # Tamaños del jugador (normal y agachado)
        self.player_normal_size = (32, 48)
        self.player_agachado_size = (int(32 * self.scale), int(24 * self.scale))
        
        self.bullet_size = (16, 16)
        self.ship_size = (64, 64)
        # Velocidad de desplazamiento del fondo
        self.fondo_speed = 3

        # Estados del jugador
        self.salto = False
        self.en_suelo = True
        self.salto_vel_inicial = 5.0
        self.gravedad = 1.0
        self.salto_vel = self.salto_vel_inicial
        
        # Nuevas variables para agacharse
        self.agachado = False
        self.agachado_temporizador = 0
        self.agachado_duracion_max = 30  # Frames máximo agachado

        self.current_frame = 0
        self.frame_speed = 10
        self.frame_count = 0

        # Velocidad base de la bala (en píxeles/frame, negativa porque va de der→izq)
        self.velocidad_bala = -12
        self.bala_disparada = False
        self.fondo_x1 = 0
        self.fondo_x2 = start_w
        
        self._apply_resolution(start_w, start_h, reset_positions=True)
        self._reset_estado_juego()

    # ----------------- resolución / assets -----------------
    def _apply_resolution(self, w: int, h: int, reset_positions: bool) -> None:
        self.w, self.h = int(w), int(h)

        self.scale = min(self.w / BASE_W, self.h / BASE_H) * EXTRA_SCALE
        self.scale = max(1.0, self.scale)

        self.margin = int(50 * self.scale)
        ground_offset = int(80 * self.scale)
        self.ground_y = self.h - ground_offset

        # Escalar tamaños
        self.player_normal_size = (int(32 * self.scale), int(48 * self.scale))
        self.player_agachado_size = (int(32 * self.scale), int(24 * self.scale))   # altura reducida
        self.bullet_size = (int(16 * self.scale), int(16 * self.scale))
        self.ship_size = (int(64 * self.scale), int(64 * self.scale))
        self.fondo_speed = max(1, int(2 * self.scale))

        self.salto_vel_inicial = 15 * self.scale
        self.gravedad = 1 * self.scale
        self.salto_vel = self.salto_vel_inicial

        self.decision_window = int(500 * self.scale)

        self.fuente = pygame.font.SysFont("Arial", int(24 * self.scale))
        self.fuente_chica = pygame.font.SysFont("Arial", int(18 * self.scale))

        self._cargar_assets()

        if reset_positions or not hasattr(self, "jugador"):
            self.jugador = pygame.Rect(self.margin, self.ground_y - self.player_normal_size[1],
                                      self.player_normal_size[0], self.player_normal_size[1])
            self.bala = pygame.Rect(
                self.w - self.margin,
                self.ground_y - self.bullet_size[1] - 50,  
                self.bullet_size[0],
                self.bullet_size[1],
            )
            self.nave = pygame.Rect(
                self.w - int(100 * self.scale),
                self.ground_y - self.ship_size[1],
                self.ship_size[0],
                self.ship_size[1],
            )

    def _cargar_assets(self) -> None:
        def safe_load(path: str, size: Tuple[int, int], fallback_color=(200, 200, 200, 255)) -> pygame.Surface:
            try:
                img = pygame.image.load(path).convert_alpha()
                return pygame.transform.smoothscale(img, size)
            except Exception:
                surf = pygame.Surface(size, pygame.SRCALPHA)
                surf.fill(fallback_color)
                return surf

        base = os.path.dirname(__file__)
        self.jugador_frames = [
            safe_load(os.path.join(base, "assets/sprites/mono_frame_1.png"), self.player_normal_size),
            safe_load(os.path.join(base, "assets/sprites/mono_frame_2.png"), self.player_normal_size),
            safe_load(os.path.join(base, "assets/sprites/mono_frame_3.png"), self.player_normal_size),
            safe_load(os.path.join(base, "assets/sprites/mono_frame_4.png"), self.player_normal_size),
        ]
        
        self.bala_img = safe_load(
            os.path.join(base, "assets/sprites/ball.png"),
            self.bullet_size,
            (160, 120, 255, 255),
        )
        self.fondo_img = safe_load(
            os.path.join(base, "assets/game/fondo2.png"),
            (self.w, self.h),
            (40, 40, 40, 255),
        )
        self.nave_img = safe_load(
            os.path.join(base, "assets/game/ufo.png"),
            self.ship_size,
            (140, 255, 200, 255),
        )

    def _toggle_fullscreen(self) -> None:
        self._fullscreen = not self._fullscreen
        if self._fullscreen:
            info = pygame.display.Info()
            w = info.current_w or self.w
            h = info.current_h or self.h
            self.pantalla = pygame.display.set_mode((w, h), pygame.FULLSCREEN)
            self._apply_resolution(w, h, reset_positions=True)
        else:
            # Volver a ventana fija BASE_W x BASE_H
            self.pantalla = pygame.display.set_mode((BASE_W, BASE_H), self._flags)
            self._apply_resolution(BASE_W, BASE_H, reset_positions=True)
        self._reset_estado_juego()

    # ----------------- estado juego / modelo -----------------
    def _reset_estado_juego(self) -> None:
        self.jugador.x, self.jugador.y = self.margin, self.ground_y - self.player_normal_size[1]
        self.jugador.width, self.jugador.height = self.player_normal_size
        self.nave.x, self.nave.y = self.w - int(100 * self.scale), self.ground_y - self.ship_size[1]
        
        # Rango: desde el suelo (ground_y - tamaño_balay) hasta un máximo (por ejemplo, suelo - 150 px)
        min_altura = self.ground_y - self.bullet_size[1] - 50   # un poco más bajo que el suelo
        max_altura = self.ground_y - self.bullet_size[1] - 150  # más arriba
        # Ajustar para que no salga de la pantalla
        min_altura = max(min_altura, 50)
        max_altura = max(max_altura, min_altura + 50)
        self.bala.y = random.randint(int(min_altura), int(max_altura))
        
        self.bala.x = self.w - self.margin
        self.bala_disparada = False
        self.velocidad_bala = int(-10 * self.scale)
        self.salto = False
        self.en_suelo = True
        self.salto_vel = self.salto_vel_inicial
        self.agachado = False
        self.agachado_temporizador = 0
        self._decision_frame_counter = 0
        self.fondo_x1 = 0
        self.fondo_x2 = self.w

    def _reset_modelo(self) -> None:
        self.modelo = None
        self.scaler = None
        self.modelo_entrenado = False
        self.clase_unica = None
        self.ultima_accion_proba = None

    # ----------------- acciones del jugador -----------------
    def iniciar_salto(self) -> None:
        """Inicia el salto si está en el suelo y no está agachado"""
        if self.en_suelo and not self.agachado:
            self.salto = True
            self.en_suelo = False

    def iniciar_agacharse(self) -> None:
        """Inicia la acción de agacharse solo si está en el suelo y no está saltando"""
        if self.en_suelo and not self.salto and not self.agachado:
            self.agachado = True
            self.agachado_temporizador = 0
            # Cambiar el tamaño del jugador
            self.jugador.height = self.player_agachado_size[1]
            self.jugador.y = self.ground_y - self.player_agachado_size[1]

    def terminar_agacharse(self) -> None:
        """Vuelve a la posición normal"""
        if self.agachado:
            self.agachado = False
            self.jugador.height = self.player_normal_size[1]
            self.jugador.y = self.ground_y - self.player_normal_size[1]

    def manejar_salto(self) -> None:
        """Maneja la física del salto"""
        if self.salto:
            self.jugador.y -= int(self.salto_vel)
            self.salto_vel -= self.gravedad
            if self.jugador.y >= self.ground_y - self.jugador.height:
                self.jugador.y = self.ground_y - self.jugador.height
                self.salto = False
                self.salto_vel = self.salto_vel_inicial
                self.en_suelo = True

    def manejar_agachado(self) -> None:
        """Maneja la lógica de estar agachado"""
        if self.agachado:
            self.agachado_temporizador += 2
            
            if self.agachado_temporizador >= self.agachado_duracion_max:
                self.terminar_agacharse()

    # ----------------- bala -----------------
    def disparar_bala(self) -> None:
        if not self.bala_disparada:
            self.velocidad_bala = int(random.randint(-20, -15) * self.scale)
            ALTURAS = [
                self.ground_y - self.bullet_size[1] - 20,   # muy baja  → agacharse
                self.ground_y - self.bullet_size[1] - 60,   # baja      → agacharse
            ]
            self.bala.y = random.choice(ALTURAS)
            self.bala_disparada = True

    def reset_bala(self) -> None:
        self.bala.x = self.w - self.margin
        self.bala_disparada = False

    # ----------------- datos / ML -----------------
    def registrar_decision_manual(self) -> None:
        """Registra la acción actual del jugador para entrenamiento"""
        if not self.bala_disparada:
            return
        
        distancia = abs(self.jugador.x - self.bala.x)
        altura_bala = self.bala.y   
        
        # Determinar la acción actual (prioridad: salto > agachado > quieto)
        if self.salto:
            accion = 2  # Saltando
        elif self.agachado:
            accion = 1  # Agachado
        else:
            accion = 0  # Quieto (normal)
        
        sample= Sample(
                velocidad_bala=float(self.velocidad_bala),
                distancia=float(distancia),
                altura_bala=float(altura_bala),   
                accion=accion,
            )
        repeticiones = 3 if accion == 1 else 1
        for _ in range(repeticiones):
            self.datos_modelo.append(sample)

    def entrenar_modelo(self) -> Tuple[bool, str]:
        """Entrena el modelo ML con los datos recopilados"""
        samples = list(self.datos_modelo)
        if len(samples) < 80:
            return False, "Necesitas más datos (>= 80). Juega en MANUAL."
        
        # Ahora 3 características: velocidad, distancia, altura
        X = [[s.velocidad_bala, s.distancia, s.altura_bala] for s in samples]
        y = [s.accion for s in samples] 
        
        clases = sorted(set(y))
        
        # Si solo hay una clase, modelo trivial
        if len(clases) < 2:
            self._reset_modelo()
            self.clase_unica = int(clases[0])
            self.modelo_entrenado = True
            tipos = {0: "SIEMPRE QUIETO", 1: "SIEMPRE AGACHADO", 2: "SIEMPRE SALTA"}
            return True, f"Modelo trivial: {tipos.get(self.clase_unica, 'UNKNOWN')}. Junta datos de otras acciones para un modelo más fino."
        
        # Dividir datos en entrenamiento y prueba
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Escalar características
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        
        clf = MLPClassifier(
            hidden_layer_sizes=(6, 4, 3),  
            activation="relu",
            solver="adam",
            max_iter=300000,
            random_state=42,
        )
        clf.fit(X_train, y_train)
        acc = clf.score(X_test, y_test)
        
        self._reset_modelo()
        self.scaler = scaler
        self.modelo = clf
        self.modelo_entrenado = True
        return True, f"MLP entrenado . Accuracy test ≈ {acc:.3f}"

    def decision_auto_accion(self) -> int:
     """Retorna 0: quieto, 1: agacharse, 2: saltar"""
     if hasattr(self, 'ultimo_agachado_frame') and (self.current_frame - self.ultimo_agachado_frame) < 45:
        return 0
     if not self.modelo_entrenado:
         return 0
    
    # No tomar decisiones si ya está en una acción
     if self.salto or self.agachado:
         return 0
    
     if not self.bala_disparada:
         return 0
    
    # Calcular características actuales
     distancia = abs(self.jugador.x - self.bala.x)
     altura = self.bala.y
    
    # Caso modelo trivial
     if self.clase_unica is not None and self.modelo is None:
         self.ultima_accion_proba = {self.clase_unica: 1.0}
         return self.clase_unica
    
    # Caso MLP normal
     if self.modelo is None or self.scaler is None:
        return 0
    
     X = [[float(self.velocidad_bala), float(distancia), float(altura)]]
     Xs = self.scaler.transform(X)
    
     if hasattr(self.modelo, "predict_proba"):
         probabilidades = self.modelo.predict_proba(Xs)[0]
         clases_modelo = self.modelo.classes_
        
        # Crear diccionario completo para mostrar
         proba_dict = {0: 0.0, 1: 0.0, 2: 0.0}
         for i, cls in enumerate(clases_modelo):
             proba_dict[cls] = probabilidades[i]
         self.ultima_accion_proba = proba_dict
        
        # Elegir clase con mayor probabilidad
         idx_max = np.argmax(probabilidades)
         accion = int(clases_modelo[idx_max])
     else:
         accion = int(self.modelo.predict(Xs)[0])
         self.ultima_accion_proba = {accion: 1.0}
    
     return accion
        
    # ----------------- export / gráficas -----------------
    def exportar_datos_csv(self) -> str:
        """
        Exporta el contenido de self.datos_modelo a un CSV sencillo.
        Devuelve un mensaje con la ruta del archivo o el motivo del fallo.
        """
        if not self.datos_modelo:
            return "No hay datos para exportar."

        base = os.path.dirname(__file__)
        ruta = os.path.join(base, "datos_mlp.csv")

        try:
            with open(ruta, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["velocidad_bala", "distancia", "altura_bala", "accion"])
                for s in self.datos_modelo:
                    writer.writerow([s.velocidad_bala, s.distancia, s.altura_bala, s.accion])
        except Exception as e:
            return f"Error al guardar CSV: {e}"

        return f"CSV guardado en datos_mlp.csv ({len(self.datos_modelo)} filas)."
    # ----------------- menú -----------------
    def _dibujar_menu(self, msg: str = "") -> None:
        self.pantalla.fill(self.NEGRO)
        titulo = self.fuente.render("MENÚ", True, self.BLANCO)
        self.pantalla.blit(titulo, (self.w // 2 - titulo.get_width() // 2, int(60 * self.scale)))

        opciones = [
            "M - Manual (reinicia dataset y borra modelo)",
            "A - Auto (usa MLP; sin modelo NO hace nada)",
            "T - Entrenar MLP",
            "C - Exportar datos a CSV",
            "F - Fullscreen (toggle)",
            "Q - Salir",
            
        ]
        x0 = int(80 * self.scale)
        y = int(140 * self.scale)
        line_h = self.fuente.get_linesize()
        pad = max(6, int(6 * self.scale))
        for op in opciones:
            t = self.fuente.render(op, True, self.BLANCO)
            self.pantalla.blit(t, (x0, y))
            y += line_h + pad

        y += int(8 * self.scale)
        estado = [
            f"Memoria: {len(self.datos_modelo)} | Modelo: {'sí' if self.modelo_entrenado else 'no'}",
            f"Resolución: {self.w}x{self.h} | scale≈{self.scale:.2f}",
        ]
        for line in estado:
            t = self.fuente_chica.render(line, True, self.GRIS)
            self.pantalla.blit(t, (x0, y))
            y += self.fuente_chica.get_linesize()

        if msg:
            mm = self.fuente_chica.render(msg, True, self.AMARILLO)
            self.pantalla.blit(mm, (x0, y + int(12 * self.scale)))

        pygame.display.flip()

    def mostrar_menu(self) -> None:
        msg = ""
        esperando = True
        self._decision_frame_counter = 0
        while esperando and self.corriendo:
            self._dibujar_menu(msg)
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    self.corriendo = False
                    esperando = False
                    break
                if e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_m:
                        self.modo_auto = False
                        self.datos_modelo.clear()
                        self._reset_modelo()
                        self._reset_estado_juego()
                        esperando = False
                        break
                    if e.key == pygame.K_a:
                        if not self.modelo_entrenado:
                            msg = "Primero entrena el MLP (T) en esta sesión."
                        else:
                            self.modo_auto = True
                            self._reset_estado_juego()
                            esperando = False
                            break
                    if e.key == pygame.K_t:
                        ok, info = self.entrenar_modelo()
                        msg = info if ok else f"Error: {info}"
                    if e.key == pygame.K_c:
                        msg = self.exportar_datos_csv()
                    if e.key == pygame.K_f:
                        self._toggle_fullscreen()
                    if e.key == pygame.K_q:
                        self.corriendo = False
                        esperando = False
                        return

    # ----------------- render / loop -----------------
    def _update_frame(self) -> None:
        # Dibujar fondo
        self.fondo_x1 -= self.fondo_speed
        self.fondo_x2 -= self.fondo_speed
        if self.fondo_x1 <= -self.w:
            self.fondo_x1 = self.w
        if self.fondo_x2 <= -self.w:
            self.fondo_x2 = self.w
        self.pantalla.blit(self.fondo_img, (self.fondo_x1, 0))
        self.pantalla.blit(self.fondo_img, (self.fondo_x2, 0))

        if self.agachado:
        # Tomar el frame actual y escalarlo al tamaño agachado
            current_surf = self.jugador_frames[self.current_frame]
            scaled_surf = pygame.transform.scale(current_surf, self.player_agachado_size)
            self.pantalla.blit(scaled_surf, (self.jugador.x, self.jugador.y))
        else:
            # Animación normal solo si no está agachado
            self.frame_count += 1
            if self.frame_count >= self.frame_speed:
                self.current_frame = (self.current_frame + 1) % len(self.jugador_frames)
                self.frame_count = 0
            self.pantalla.blit(self.jugador_frames[self.current_frame], (self.jugador.x, self.jugador.y))
        
        # Dibujar nave
        self.pantalla.blit(self.nave_img, (self.nave.x, self.nave.y))

        # Dibujar bala
        if self.bala_disparada:
            self.bala.x += self.velocidad_bala
        if self.bala.x < -self.bullet_size[0]:
            self.reset_bala()
        self.pantalla.blit(self.bala_img, (self.bala.x, self.bala.y))

        # Detectar colisión (ajustado para agachado)
        if self.agachado:
            # Rectángulo de colisión más pequeño cuando está agachado
            collision_rect = pygame.Rect(
                self.jugador.x,
                self.jugador.y + self.player_agachado_size[1] // 2,
                self.player_agachado_size[0],
                self.player_agachado_size[1] // 2
            )
        else:
            collision_rect = self.jugador
        
        if collision_rect.colliderect(self.bala):
            self._reset_estado_juego()

    def loop(self) -> None:
        reloj = pygame.time.Clock()
        self.mostrar_menu()

        while self.corriendo:
            accion_frame = 0  # Por defecto quieto

            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    self.corriendo = False
                elif e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_q:
                        self.corriendo = False
                    elif e.key in (pygame.K_ESCAPE, pygame.K_p):
                        # Reiniciamos el estado del juego y volvemos al menú
                        self._reset_estado_juego()
                        self.mostrar_menu()
                    elif e.key == pygame.K_f:
                        self._toggle_fullscreen()
                    elif e.key == pygame.K_SPACE and (not self.modo_auto) and self.en_suelo and not self.agachado:
                        accion_frame = 1  # Saltar
                        self.iniciar_salto()
                    elif e.key == pygame.K_DOWN and (not self.modo_auto) and self.en_suelo and not self.salto:
                        accion_frame = 2  # Agacharse
                        self.iniciar_agacharse()
                
                # Tecla para dejar de agacharse
                elif e.type == pygame.KEYUP:
                    if e.key == pygame.K_DOWN and self.agachado and not self.modo_auto:
                        self.terminar_agacharse()

            if not self.corriendo:
                break

            # Modo automático
            if self.modo_auto:
                accion = self.decision_auto_accion()
                if accion == 2 and not self.salto and self.en_suelo and not self.agachado:
                    self.iniciar_salto()
                elif accion == 1 and not self.agachado and self.en_suelo and not self.salto:
                    self.iniciar_agacharse()
            else:
                # En modo manual registramos la acción
                self.registrar_decision_manual()

            # Manejar estados
            if self.salto:
                self.manejar_salto()
            if self.agachado:
                self.manejar_agachado()

            # Lógica de disparo
            if not self.bala_disparada:
                self.disparar_bala()

            self._update_frame()
            pygame.display.flip()
            reloj.tick(45)

        pygame.quit()


def main() -> None:
    Juego().loop()


if __name__ == "__main__":
    main()