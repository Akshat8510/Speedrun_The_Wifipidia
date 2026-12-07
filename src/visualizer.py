# src/visualizer.py
import tempfile
import os
from pyvis.network import Network


def create_graph(path_list, output_path=None):
    """Build an interactive HTML graph for *path_list* and save it to a file.

    Parameters
    ----------
    path_list : list[str]
        Ordered list of article titles forming the path, e.g. ['A', 'B', 'C'].
    output_path : str | None
        Where to write the HTML file.  When None (the default) a unique
        temporary file is created so concurrent users cannot overwrite each
        other's output.

    Returns
    -------
    str
        Absolute path to the generated HTML file.
    """
    net = Network(height='400px', width='100%', bgcolor='#0E1117', font_color='white')

    for i, node in enumerate(path_list):
        # Start = blue, end = pink/red, intermediate = hacker green
        if i == 0:
            color = '#00b4d8'
        elif i == len(path_list) - 1:
            color = '#ff006e'
        else:
            color = '#00ff41'

        net.add_node(node, label=node, color=color, title=node)

        if i > 0:
            net.add_edge(path_list[i - 1], node, color='white')

    net.repulsion(node_distance=100, spring_length=200)

    if output_path is None:
        # NamedTemporaryFile with delete=False so the caller can open it after
        # this function returns, then delete it once it has been read.
        fd, output_path = tempfile.mkstemp(suffix='.html')
        os.close(fd)

    net.save_graph(output_path)
    return output_path
