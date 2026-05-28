"""
visualize_graph.py
Genera una visualización interactiva del grafo de ontología en el browser.

Uso:
  python3 visualize_graph.py
"""

import pickle
import webbrowser
from pathlib import Path
from pyvis.network import Network

GRAPH_CACHE = Path(__file__).parent / "graph_cache.pkl"
OUTPUT_HTML = Path(__file__).parent / "graph.html"

# Colores por tipo de nodo
DOC_NODES = {"codigo_honor", "ejemplos_faltas", "practicas_campo", "graduacion", "tutorial_codigo"}
DOC_LABELS = {
    "codigo_honor": "Código de Honor",
    "ejemplos_faltas": "Ejemplos Faltas",
    "practicas_campo": "Prácticas de Campo",
    "graduacion": "Graduación",
    "tutorial_codigo": "Tutorial Código Honor",
}

COLOR_ROOT     = "#C0392B"   # rojo     → nodo USFQ
COLOR_DOC      = "#2980B9"   # azul     → documentos
COLOR_CONCEPT  = "#27AE60"   # verde    → conceptos
COLOR_EDGE     = "#7F8C8D"   # gris     → aristas

def load_graph():
    with open(GRAPH_CACHE, "rb") as f:
        return pickle.load(f)

def build_visual(nx_graph):
    net = Network(
        height="95vh",
        width="100%",
        directed=True,
        bgcolor="#ffffff",
        font_color="#222222",
        notebook=False,
    )
    net.barnes_hut(gravity=-8000, central_gravity=0.3, spring_length=150)

    for node, data in nx_graph.nodes(data=True):
        label = data.get("label", str(node))
        node_type = data.get("type", "concepto")

        if node_type == "institucion":
            color = COLOR_ROOT
            size  = 40
            title = "Institución raíz"
        elif node_type == "documento":
            color = COLOR_DOC
            size  = 30
            title = f"Documento: {label}"
        else:
            color = COLOR_CONCEPT
            size  = 18
            title = data.get("descripcion", label)

        net.add_node(
            str(node),
            label=label[:40],
            color=color,
            size=size,
            title=title,
            font={"size": 12, "color": "#222222"},
        )

    for src, dst, data in nx_graph.edges(data=True):
        rel = data.get("type", data.get("relation", ""))
        net.add_edge(
            str(src),
            str(dst),
            label=rel,
            color=COLOR_EDGE,
            arrows="to",
            font={"size": 9, "color": "#555555", "align": "middle"},
        )

    return net

def main():
    print(f"Cargando grafo desde {GRAPH_CACHE}...")
    G = load_graph()
    print(f"  {G.number_of_nodes()} nodos, {G.number_of_edges()} aristas")

    print("Construyendo visualización...")
    net = build_visual(G)

    # Leyenda en el título de la página
    net.set_options("""
    {
      "interaction": {
        "hover": true,
        "tooltipDelay": 100,
        "zoomView": true,
        "dragView": true
      },
      "physics": {
        "enabled": true,
        "stabilization": { "iterations": 200 }
      }
    }
    """)

    net.save_graph(str(OUTPUT_HTML))

    # Inyectar leyenda en el HTML generado
    html = OUTPUT_HTML.read_text()
    legend = """
    <div style="position:fixed;top:12px;left:12px;background:#f8f8f8;
                padding:12px 16px;border-radius:8px;font-family:sans-serif;
                font-size:13px;color:#222;z-index:9999;border:1px solid #ccc;
                box-shadow:0 2px 6px rgba(0,0,0,0.15)">
      <b>Grafo de Ontología USFQ</b><br><br>
      <span style="color:#C0392B">●</span> USFQ (raíz)<br>
      <span style="color:#2980B9">●</span> Documentos<br>
      <span style="color:#27AE60">●</span> Conceptos<br>
      <br><i style="color:#888">Arrastra · Zoom · Hover para detalles</i>
    </div>
    """
    html = html.replace("</body>", legend + "\n</body>")
    OUTPUT_HTML.write_text(html)

    print(f"Grafo guardado en: {OUTPUT_HTML}")
    print("Abriendo en el browser...")
    webbrowser.open(OUTPUT_HTML.as_uri())

if __name__ == "__main__":
    main()
