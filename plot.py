import networkx as nx
import numpy as np

# https://developers.google.com/mediapipe/solutions/vision/hand_landmarker
HAND_EDGE_PAIRS = np.array([[0, 1], [1, 2], [2, 3], [3, 4],
                            [0, 5], [5, 6], [6, 7], [7, 8],
                            [5, 9], [9, 10], [10, 11], [11, 12],
                            [9, 13], [13, 14], [14, 15], [15, 16],
                            [13, 17], [17, 18], [18, 19], [19, 20],
                            [17, 0]])

def plot_hand(x, y, invert=True, **kwargs):
    """ plots wire frams of hand poses, consistent with mediapipe

    Args:
        x (np.array): (21, n_trial) position to plot horizontally
        y (np.array): (21, n_trial) positions to plot vertically
        invert (bool): if True, swaps left right and up down
    """
    if invert:
        # swap left right and up down
        x = -x
        y = -y
        
    for trial_idx in range(x.shape[1]):
        # build graph of hand pose
        g = nx.Graph()
        for i, (_x, _y) in enumerate(zip(x[:, trial_idx],
                                         y[:, trial_idx])):
            g.add_node(i, pos=(_x, _y))
        g.add_edges_from(HAND_EDGE_PAIRS)

        # plot
        node_positions = nx.get_node_attributes(g, 'pos')
        nx.draw(g, pos=node_positions, with_labels=False, node_size=0,
                font_size=12, **kwargs)
