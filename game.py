import pygame
import random
import numpy as np

# Initialisation de Pygame
pygame.init()

# Constantes du jeu
WINDOW_WIDTH = 800
WINDOW_HEIGHT = 600
PADDLE_WIDTH = 15
PADDLE_HEIGHT = 90
BALL_SIZE = 15
PADDLE_SPEED = 5
BALL_SPEED_X = 5
BALL_SPEED_Y = 5

# Couleurs
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

class Paddle:
    """Classe représentant une raquette (paddle)"""
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.width = PADDLE_WIDTH
        self.height = PADDLE_HEIGHT
        self.speed = PADDLE_SPEED
        self.rect = pygame.Rect(x, y, PADDLE_WIDTH, PADDLE_HEIGHT)
    
    def move_up(self):
        """Déplacer la raquette vers le haut"""
        if self.y > 0:
            self.y -= self.speed
            self.rect.y = self.y
    
    def move_down(self):
        """Déplacer la raquette vers le bas"""
        if self.y < WINDOW_HEIGHT - PADDLE_HEIGHT:
            self.y += self.speed
            self.rect.y = self.y
    
    def ai_move(self, ball_y):
        """Mouvement automatique de l'IA (suit la balle)"""
        if self.y + PADDLE_HEIGHT/2 < ball_y - 10:
            self.move_down()
        elif self.y + PADDLE_HEIGHT/2 > ball_y + 10:
            self.move_up()
    
    def draw(self, screen):
        """Dessiner la raquette à l'écran"""
        pygame.draw.rect(screen, WHITE, self.rect)

class Ball:
    """Classe représentant la balle"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Réinitialiser la position de la balle au centre"""
        self.x = WINDOW_WIDTH // 2
        self.y = WINDOW_HEIGHT // 2
        self.speed_x = BALL_SPEED_X * random.choice([-1, 1])
        self.speed_y = BALL_SPEED_Y * random.choice([-1, 1])
        self.rect = pygame.Rect(self.x, self.y, BALL_SIZE, BALL_SIZE)
    
    def move(self):
        """Déplacer la balle"""
        self.x += self.speed_x
        self.y += self.speed_y
        self.rect.x = self.x
        self.rect.y = self.y
        
        # Rebond sur les murs haut et bas
        if self.y <= 0 or self.y >= WINDOW_HEIGHT - BALL_SIZE:
            self.speed_y *= -1
    
    def draw(self, screen):
        """Dessiner la balle à l'écran"""
        pygame.draw.rect(screen, WHITE, self.rect)

class PongGame:
    """Classe principale du jeu PONG"""
    def __init__(self, mode="RL_vs_AI"):
        """
        Modes disponibles:
        - "RL_vs_AI": Agent RL vs IA simple
        - "RL_vs_Human": Agent RL vs Joueur humain
        - "RL_vs_RL": Agent RL vs Agent RL
        """
        self.mode = mode
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption(f"PONG - {mode}")
        self.clock = pygame.time.Clock()
        
        # Création des raquettes
        self.player_paddle = Paddle(50, WINDOW_HEIGHT//2 - PADDLE_HEIGHT//2)
        self.opponent_paddle = Paddle(WINDOW_WIDTH - 50 - PADDLE_WIDTH, 
                                      WINDOW_HEIGHT//2 - PADDLE_HEIGHT//2)
        
        # Création de la balle
        self.ball = Ball()
        
        # Scores
        self.player_score = 0
        self.opponent_score = 0
        
        # Police pour afficher le score
        self.font = pygame.font.Font(None, 74)
        
        # Pour la visualisation
        self.render_game = True
    
    def get_state(self):
        """
        Retourne l'état actuel du jeu pour l'agent RL
        État = [position_paddle_y, position_balle_x, position_balle_y, vitesse_balle_y]
        """
        # Normalisation des valeurs entre 0 et 1
        paddle_y_norm = self.player_paddle.y / WINDOW_HEIGHT
        ball_x_norm = self.ball.x / WINDOW_WIDTH
        ball_y_norm = self.ball.y / WINDOW_HEIGHT
        ball_speed_y_norm = (self.ball.speed_y + BALL_SPEED_Y) / (2 * BALL_SPEED_Y)
        
        return (paddle_y_norm, ball_x_norm, ball_y_norm, ball_speed_y_norm)
    
    def discretize_state(self, state, n_bins=10):
        """
        Discrétise l'état continu en état discret
        Convertit les valeurs continues en indices de bins
        """
        discrete_state = []
        for value in state:
            # Convertir en index de bin (0 à n_bins-1)
            bin_index = int(value * (n_bins - 1))
            bin_index = max(0, min(n_bins - 1, bin_index))  # Limiter entre 0 et n_bins-1
            discrete_state.append(bin_index)
        
        return tuple(discrete_state)
    
    def step(self, action_player, action_opponent=None):
        """
        Exécute une étape du jeu
        Actions: 0 = rester, 1 = monter, 2 = descendre
        Retourne: state, reward, done, info
        """
        # Action du joueur (agent RL)
        if action_player == 1:
            self.player_paddle.move_up()
        elif action_player == 2:
            self.player_paddle.move_down()
        
        # Action de l'adversaire selon le mode
        if self.mode == "RL_vs_AI":
            # IA simple qui suit la balle
            self.opponent_paddle.ai_move(self.ball.y)
        elif self.mode == "RL_vs_Human":
            # Contrôle humain (géré dans main.py)
            if action_opponent == 1:
                self.opponent_paddle.move_up()
            elif action_opponent == 2:
                self.opponent_paddle.move_down()
        elif self.mode == "RL_vs_RL":
            # Deuxième agent RL
            if action_opponent == 1:
                self.opponent_paddle.move_up()
            elif action_opponent == 2:
                self.opponent_paddle.move_down()
        
        # Déplacer la balle
        self.ball.move()
        
        # Initialiser la récompense
        reward = 0
        done = False
        ball_touched = False
        
        # Collision avec la raquette du joueur (gauche)
        if (self.ball.rect.colliderect(self.player_paddle.rect) and 
            self.ball.speed_x < 0):
            self.ball.speed_x *= -1
            reward = 0.1  # Récompense pour toucher la balle
            ball_touched = True
        
        # Collision avec la raquette de l'adversaire (droite)
        if (self.ball.rect.colliderect(self.opponent_paddle.rect) and 
            self.ball.speed_x > 0):
            self.ball.speed_x *= -1
        
        # La balle sort à gauche (joueur perd)
        if self.ball.x <= 0:
            self.opponent_score += 1
            reward = -1  # Pénalité
            done = True
            self.ball.reset()
        
        # La balle sort à droite (joueur gagne)
        if self.ball.x >= WINDOW_WIDTH:
            self.player_score += 1
            reward = 1  # Récompense
            done = True
            self.ball.reset()
        
        # Obtenir le nouvel état
        next_state = self.get_state()
        
        info = {
            'player_score': self.player_score,
            'opponent_score': self.opponent_score,
            'ball_touched': ball_touched
        }
        
        return next_state, reward, done, info
    
    def render(self):
        """Affiche le jeu à l'écran"""
        if not self.render_game:
            return
        
        # Effacer l'écran
        self.screen.fill(BLACK)
        
        # Dessiner la ligne centrale
        pygame.draw.aaline(self.screen, WHITE, 
                          (WINDOW_WIDTH//2, 0), 
                          (WINDOW_WIDTH//2, WINDOW_HEIGHT))
        
        # Dessiner les raquettes et la balle
        self.player_paddle.draw(self.screen)
        self.opponent_paddle.draw(self.screen)
        self.ball.draw(self.screen)
        
        # Afficher les scores
        player_text = self.font.render(str(self.player_score), True, WHITE)
        opponent_text = self.font.render(str(self.opponent_score), True, WHITE)
        self.screen.blit(player_text, (WINDOW_WIDTH//4, 20))
        self.screen.blit(opponent_text, (3*WINDOW_WIDTH//4, 20))
        
        # Mettre à jour l'affichage
        pygame.display.flip()
        self.clock.tick(60)  # 60 FPS
    
    def reset(self):
        """Réinitialise le jeu"""
        self.player_paddle.y = WINDOW_HEIGHT//2 - PADDLE_HEIGHT//2
        self.player_paddle.rect.y = self.player_paddle.y
        self.opponent_paddle.y = WINDOW_HEIGHT//2 - PADDLE_HEIGHT//2
        self.opponent_paddle.rect.y = self.opponent_paddle.y
        self.ball.reset()
        
        return self.get_state()
    
    def close(self):
        """Ferme le jeu"""
        pygame.quit()