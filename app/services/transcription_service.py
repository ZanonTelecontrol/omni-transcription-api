import logging

from faster_whisper import WhisperModel

from app.utils.config import get_whisper_model

logger = logging.getLogger(__name__)


class TranscriptionService:
    def __init__(self) -> None:
        self._model: WhisperModel | None = None

    def load_model(self) -> None:
        """
        Carrega o modelo faster-whisper configurado via WHISPER_MODEL.
        Levanta RuntimeError se o modelo não puder ser carregado.
        Deve ser chamado UMA VEZ no lifespan de startup.
        """
        model_size: str = get_whisper_model()
        logger.info("Carregando modelo Whisper '%s'...", model_size)
        try:
            self._model = WhisperModel(model_size, device="cpu", compute_type="int8")
            logger.info("Modelo '%s' carregado com sucesso.", model_size)
        except Exception as exc:
            logger.exception("Falha ao carregar o modelo Whisper '%s'.", model_size)
            raise RuntimeError(f"Falha ao carregar o modelo: {exc}") from exc

    def transcribe(self, audio_path: str) -> str:
        """
        Transcreve o arquivo de áudio no caminho informado.

        Args:
            audio_path: caminho absoluto ou relativo para o arquivo de áudio.

        Returns:
            Texto completo transcrito (concatenação de todos os segmentos).

        Raises:
            RuntimeError: se o modelo não estiver carregado.
            ValueError: se o áudio for corrompido ou indecodificável.
        """
        if self._model is None:
            raise RuntimeError("Modelo não disponível.")
        try:
            segments, _ = self._model.transcribe(
                audio_path, language="pt", task="transcribe"
            )
            return "".join(segment.text for segment in segments)
        except RuntimeError:
            raise
        except Exception as exc:
            raise ValueError(f"Áudio indecodificável: {exc}") from exc

    @property
    def is_available(self) -> bool:
        return self._model is not None
