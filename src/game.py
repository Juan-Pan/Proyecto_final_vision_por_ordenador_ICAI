import cv2
import numpy as np
import copy

class BrickBreakerGame:
    # clase para manejar el estado y logica del juego brick breaker
    
    def __init__(self, frame_width, frame_height):
        self.frame_width = frame_width
        self.frame_height = frame_height
        
        # configuracion de la paleta
        self.paddle_width = 120
        self.paddle_height = 15
        self.paddle_x = frame_width // 2
        self.paddle_y = frame_height - 50
        self.paddle_color = (0, 255, 0)  # verde
        
        # configuracion de la pelota
        self.ball_radius = 10
        self.ball_x = float(frame_width // 2)
        self.ball_y = float(frame_height // 2)
        self.ball_speed_x = 5.0
        self.ball_speed_y = -5.0
        self.ball_color = (0, 255, 255)  # amarillo
        
        # configuracion de los ladrillos
        self.brick_rows = 5
        self.brick_cols = 10
        self.brick_width = frame_width // self.brick_cols
        self.brick_height = 20
        self.brick_padding = 5
        self.brick_offset_top = 50
        self.bricks = self._create_bricks()
        
        # colores de los ladrillos por fila
        self.brick_colors = [
            (0, 0, 255),    # rojo
            (0, 165, 255),  # naranja
            (0, 255, 255),  # amarillo
            (0, 255, 0),    # verde
            (255, 0, 0)     # azul
        ]
        
        # estado del juego
        self.lives = 3
        self.score = 0
        self.game_over = False
        self.victory = False
        self.paused = False
        
    def _create_bricks(self):
        # crea la matriz de ladrillos
        bricks = []
        for row in range(self.brick_rows):
            brick_row = []
            for col in range(self.brick_cols):
                brick_x = col * self.brick_width
                brick_y = self.brick_offset_top + row * self.brick_height
                brick_row.append({
                    'x': brick_x,
                    'y': brick_y,
                    'visible': True
                })
            bricks.append(brick_row)
        return bricks
    
    def update_paddle_position(self, x_position):
        # actualiza la posicion de la paleta basado en la posicion x del objeto rojo detectado
        if x_position is not None:
            self.paddle_x = int(x_position)
            # mantener la paleta dentro de los limites
            if self.paddle_x - self.paddle_width // 2 < 0:
                self.paddle_x = self.paddle_width // 2
            if self.paddle_x + self.paddle_width // 2 > self.frame_width:
                self.paddle_x = self.frame_width - self.paddle_width // 2
    
    def update_ball(self):
        # actualiza la fisica de la pelota
        if self.paused or self.game_over or self.victory:
            return
        
        # mover la pelota
        self.ball_x += self.ball_speed_x
        self.ball_y += self.ball_speed_y
        
        # rebote en las paredes laterales
        if self.ball_x - self.ball_radius <= 0 or self.ball_x + self.ball_radius >= self.frame_width:
            self.ball_speed_x = -self.ball_speed_x
        
        # rebote en la pared superior
        if self.ball_y - self.ball_radius <= 0:
            self.ball_speed_y = -self.ball_speed_y
        
        # verificar si la pelota toca el fondo (perder vida)
        if self.ball_y + self.ball_radius >= self.frame_height:
            self.lives -= 1
            if self.lives <= 0:
                self.game_over = True
            else:
                self._reset_ball()
        
        # verificar colision con la paleta
        self._check_paddle_collision()
        
        # verificar colision con los ladrillos
        self._check_brick_collision()
        
        # verificar victoria
        self._check_victory()
    
    def _reset_ball(self):
        # reinicia la posicion de la pelota
        self.ball_x = float(self.frame_width // 2)
        self.ball_y = float(self.frame_height // 2)
        self.ball_speed_x = 5.0 if np.random.random() > 0.5 else -5.0
        self.ball_speed_y = -5.0
        self.paused = True
    
    def _check_paddle_collision(self):
        # verifica colision entre la pelota y la paleta
        paddle_left = self.paddle_x - self.paddle_width // 2
        paddle_right = self.paddle_x + self.paddle_width // 2
        paddle_top = self.paddle_y - self.paddle_height // 2
        paddle_bottom = self.paddle_y + self.paddle_height // 2
        
        # verificar si la pelota esta en el rango de la paleta
        if (paddle_left <= self.ball_x <= paddle_right and
            paddle_top <= self.ball_y + self.ball_radius <= paddle_bottom and
            self.ball_speed_y > 0):
            
            # rebote
            self.ball_speed_y = -self.ball_speed_y
            
            # ajustar angulo de rebote segun donde golpee la paleta
            hit_pos = (self.ball_x - self.paddle_x) / (self.paddle_width // 2)
            self.ball_speed_x = hit_pos * 8  # maximo 8 pixeles/frame
    
    def _check_brick_collision(self):
        # verifica colision entre la pelota y los ladrillos
        for row_idx, row in enumerate(self.bricks):
            for col_idx, brick in enumerate(row):
                if not brick['visible']:
                    continue
                
                brick_left = brick['x'] + self.brick_padding
                brick_right = brick['x'] + self.brick_width - self.brick_padding
                brick_top = brick['y'] + self.brick_padding
                brick_bottom = brick['y'] + self.brick_height - self.brick_padding
                
                # verificar colision
                if (brick_left <= self.ball_x <= brick_right and
                    brick_top <= self.ball_y <= brick_bottom):
                    
                    # destruir el ladrillo
                    brick['visible'] = False
                    self.score += 10 * (self.brick_rows - row_idx)
                    
                    # determinar direccion de rebote
                    # calcular desde que lado golpeo la pelota
                    from_left = abs(self.ball_x - brick_left)
                    from_right = abs(self.ball_x - brick_right)
                    from_top = abs(self.ball_y - brick_top)
                    from_bottom = abs(self.ball_y - brick_bottom)
                    
                    min_dist = min(from_left, from_right, from_top, from_bottom)
                    
                    if min_dist in (from_top, from_bottom):
                        self.ball_speed_y = -self.ball_speed_y
                    else:
                        self.ball_speed_x = -self.ball_speed_x
                    
                    return  # solo destruir un ladrillo por frame
    
    def _check_victory(self):
        # verifica si todos los ladrillos han sido destruidos
        for row in self.bricks:
            for brick in row:
                if brick['visible']:
                    return
        self.victory = True
    
    def draw(self, frame):
        # dibuja todos los elementos del juego en el frame
        # dibujar la paleta
        paddle_left = self.paddle_x - self.paddle_width // 2
        paddle_top = self.paddle_y - self.paddle_height // 2
        cv2.rectangle(frame, 
                     (paddle_left, paddle_top),
                     (paddle_left + self.paddle_width, paddle_top + self.paddle_height),
                     self.paddle_color, -1)
        
        # dibujar la pelota
        cv2.circle(frame, (int(self.ball_x), int(self.ball_y)), 
                  self.ball_radius, self.ball_color, -1)
        
        # dibujar los ladrillos
        for row_idx, row in enumerate(self.bricks):
            for brick in row:
                if brick['visible']:
                    brick_left = brick['x'] + self.brick_padding
                    brick_top = brick['y'] + self.brick_padding
                    brick_right = brick['x'] + self.brick_width - self.brick_padding
                    brick_bottom = brick['y'] + self.brick_height - self.brick_padding
                    cv2.rectangle(frame,
                                (brick_left, brick_top),
                                (brick_right, brick_bottom),
                                self.brick_colors[row_idx], -1)
        
        # dibujar informacion del juego
        self._draw_ui(frame)
        
        return frame
    
    def _draw_ui(self, frame):
        # dibuja la interfaz de usuario (vidas, puntuacion, mensajes)
        # puntuacion
        cv2.putText(frame, f"Score: {self.score}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # vidas
        cv2.putText(frame, f"Lives: {self.lives}", (self.frame_width - 150, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # mensajes de estado
        if self.paused and not self.game_over and not self.victory:
            cv2.putText(frame, "Presiona SPACE para continuar", 
                       (self.frame_width // 2 - 250, self.frame_height // 2),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        if self.game_over:
            cv2.putText(frame, "GAME OVER", 
                       (self.frame_width // 2 - 150, self.frame_height // 2),
                       cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
            cv2.putText(frame, "Presiona 'r' para reiniciar", 
                       (self.frame_width // 2 - 220, self.frame_height // 2 + 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        if self.victory:
            cv2.putText(frame, "VICTORIA!", 
                       (self.frame_width // 2 - 120, self.frame_height // 2),
                       cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
            cv2.putText(frame, "Presiona 'r' para reiniciar", 
                       (self.frame_width // 2 - 220, self.frame_height // 2 + 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    def reset(self):
        # reinicia el juego
        self.paddle_x = self.frame_width // 2
        self.ball_x = float(self.frame_width // 2)
        self.ball_y = float(self.frame_height // 2)
        self.ball_speed_x = 5.0
        self.ball_speed_y = -5.0
        self.bricks = self._create_bricks()
        self.lives = 3
        self.score = 0
        self.game_over = False
        self.victory = False
        self.paused = True


def detect_red_object(frame):
    # detecta un objeto de color rojo en el frame y devuelve su posicion x
    # args: frame: frame de la camara en formato bgr
    # returns: x_position: coordenada x del centroide del objeto rojo, o none si no se detecta
    
    # convertir a espacio de color hsv
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # definir rangos para el color rojo
    # el rojo esta en dos rangos en hsv (cerca de 0 y cerca de 180)
    lower_red1 = np.array([0, 100, 100])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([160, 100, 100])
    upper_red2 = np.array([180, 255, 255])
    
    # crear mascaras para ambos rangos
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    
    # combinar las mascaras
    mask = cv2.bitwise_or(mask1, mask2)
    
    # aplicar operaciones morfologicas para reducir ruido
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    # encontrar contornos
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) > 0:
        # encontrar el contorno mas grande
        largest_contour = max(contours, key=cv2.contourArea)
        
        # filtrar contornos pequenos (ruido)
        if cv2.contourArea(largest_contour) > 500:
            # calcular momentos para obtener el centroide
            M = cv2.moments(largest_contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                
                # dibujar el contorno y el centroide (opcional, para visualizacion)
                cv2.drawContours(frame, [largest_contour], -1, (0, 255, 0), 2)
                cv2.circle(frame, (cx, cy), 5, (255, 0, 0), -1)
                
                return cx
    
    return None


def play_brick_breaker(cap, window_name):
    # funcion principal del juego brick breaker
    # args: cap: objeto videocapture de opencv
    # args: window_name: nombre de la ventana de visualizacion
    
    # obtener dimensiones del frame
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # crear instancia del juego
    game = BrickBreakerGame(width, height)
    
    print("\n===== BRICK BREAKER =====")
    print("Controla la paleta con un objeto ROJO")
    print("Presiona SPACE para iniciar/pausar")
    print("Presiona 'r' para reiniciar")
    print("Presiona 'q' para salir")
    print("=========================\n")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("No se recibió frame de la cámara.")
            break
        
        # detectar objeto rojo para controlar la paleta
        red_x = detect_red_object(frame)
        game.update_paddle_position(red_x)
        
        # actualizar fisica del juego
        game.update_ball()
        
        # dibujar el juego en el frame
        frame = game.draw(frame)
        
        # mostrar el frame
        cv2.imshow(window_name, frame)
        
        # manejar teclas
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q') or key == 27:  # 'q' o esc para salir
            break
        elif key == ord(' '):  # space para pausar/reanudar
            game.paused = not game.paused
        elif key == ord('r'):  # 'r' para reiniciar
            game.reset()
    
    return False  # retornar a modo bloqueado
