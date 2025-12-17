G = networkx.Graph()

# Nodos
Para cada keypoint (endpoint o junction):
    Agregar nodo con atributos:
        - pos: (x, y) coordenadas
        - pos_norm: (x/width, y/height) normalizado
        - degree: número de conexiones
        - node_type: 'endpoint' o 'junction'

# Aristas
Para cada par de keypoints conectados en el esqueleto:
    Agregar arista con atributos:
        - length: distancia euclidiana
        - angle: arctan2(dy, dx) dirección
        - curvature: curvatura integrada del trazo

        