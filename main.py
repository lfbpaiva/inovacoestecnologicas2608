"""Detecção de objetos em vídeo com YOLO, OpenCV e yt-dlp."""

import argparse
import re
from pathlib import Path

import cv2
from ultralytics import YOLO


def criar_argumentos() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detecta e classifica objetos em um vídeo local ou do YouTube."
    )
    parser.add_argument(
        "fonte", nargs="?", default="0",
        help="Caminho do vídeo, URL do YouTube ou 0 para usar a webcam.",
    )
    parser.add_argument(
        "--modelo", default="yolo11n.pt",
        help="Arquivo do modelo YOLO (padrão: yolo11n.pt).",
    )
    parser.add_argument(
        "--confianca", type=float, default=0.40,
        help="Confiança mínima entre 0 e 1 (padrão: 0.40).",
    )
    parser.add_argument(
        "--salvar", metavar="ARQUIVO",
        help="Salva o vídeo processado, por exemplo: resultado.mp4.",
    )
    return parser.parse_args()


def obter_url_do_video(url: str) -> str:
    """Obtém uma URL direta temporária para o vídeo do YouTube."""
    try:
        import yt_dlp
    except ImportError as erro:
        raise RuntimeError(
            "Para usar YouTube, instale o yt-dlp: python -m pip install yt-dlp"
        ) from erro

    
    opcoes = {"quiet": True, "no_warnings": True, "format": "bestvideo/best"}
    try:
        with yt_dlp.YoutubeDL(opcoes) as ydl:
            informacoes = ydl.extract_info(url, download=False)
            return informacoes["url"]
    except yt_dlp.utils.DownloadError as erro:
        raise RuntimeError(f"Não foi possível acessar o vídeo do YouTube: {erro}") from erro


def preparar_fonte(fonte: str):
    
    link_markdown = re.fullmatch(r"\[[^]]*\]\((https?://[^)]+)\)", fonte.strip())
    if link_markdown:
        fonte = link_markdown.group(1)
    if fonte == "0":
        return 0
    if fonte.startswith(("http://", "https://")):
        print("Obtendo o vídeo do YouTube...")
        return obter_url_do_video(fonte)
    if not Path(fonte).is_file():
        raise FileNotFoundError(f"Vídeo não encontrado: {fonte}")
    return fonte


def criar_gravador(caminho: str, fps: float, largura: int, altura: int):
    destino = Path(caminho)
    destino.parent.mkdir(parents=True, exist_ok=True)
    codec = cv2.VideoWriter_fourcc(*"mp4v")
    gravador = cv2.VideoWriter(str(destino), codec, fps, (largura, altura))
    if not gravador.isOpened():
        raise RuntimeError(f"Não foi possível criar o arquivo: {destino}")
    return gravador


def executar(args: argparse.Namespace) -> None:
    if not 0 <= args.confianca <= 1:
        raise ValueError("A confiança deve estar entre 0 e 1.")

    modelo = YOLO(args.modelo)
    captura = cv2.VideoCapture(preparar_fonte(args.fonte))
    if not captura.isOpened():
        raise RuntimeError("Não foi possível abrir o vídeo.")

    largura = int(captura.get(cv2.CAP_PROP_FRAME_WIDTH))
    altura = int(captura.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = captura.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 0 else 30.0
    gravador = criar_gravador(args.salvar, fps, largura, altura) if args.salvar else None

    print("Detecção iniciada. Pressione Q para encerrar.")
    try:
        while True:
            sucesso, frame = captura.read()
            if not sucesso:
                break

            resultado = modelo.predict(frame, conf=args.confianca, verbose=False)[0]
            frame_anotado = resultado.plot()

            if gravador:
                gravador.write(frame_anotado)
            cv2.imshow("Deteccao de objetos - pressione Q para sair", frame_anotado)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        captura.release()
        if gravador:
            gravador.release()
        cv2.destroyAllWindows()

    if args.salvar:
        print(f"Vídeo processado salvo em: {Path(args.salvar).resolve()}")


if __name__ == "__main__":
    try:
        executar(criar_argumentos())
    except (FileNotFoundError, RuntimeError, ValueError) as erro:
        raise SystemExit(f"Erro: {erro}") from erro
