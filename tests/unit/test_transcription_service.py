"""
Testes unitários para app/services/transcription_service.py

Cobre:
  - load_model: cada valor válido de WHISPER_MODEL, valor inválido (fallback), falha no carregamento
  - transcribe: modelo não carregado, áudio corrompido, RuntimeError propagado, concatenação correta
  - is_available: antes e depois de load_model

Requirements: 2.1, 2.2, 2.3, 4.4
"""

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.services.transcription_service import TranscriptionService

# Mesmos valores aceitos por get_whisper_model() em app/utils/config.py.
DEFAULT_MODEL = "small"
VALID_MODEL_SIZES = {"tiny", "base", "small", "medium", "large"}

# Caminho do WhisperModel para patch
WHISPER_MODEL_PATH = "app.services.transcription_service.WhisperModel"


# ---------------------------------------------------------------------------
# load_model
# ---------------------------------------------------------------------------


class TestLoadModel:
    @pytest.mark.parametrize("model_size", sorted(VALID_MODEL_SIZES))
    def test_load_model_valid_model_sizes(self, model_size: str, monkeypatch: pytest.MonkeyPatch):
        """Para cada tamanho válido, WhisperModel deve ser chamado com o tamanho correto."""
        monkeypatch.setenv("WHISPER_MODEL", model_size)

        mock_whisper = MagicMock()
        with patch(WHISPER_MODEL_PATH, return_value=mock_whisper) as mock_cls:
            service = TranscriptionService()
            service.load_model()

            mock_cls.assert_called_once_with(model_size, device="cpu", compute_type="int8")

    def test_load_model_invalid_env_falls_back_to_small(self, monkeypatch: pytest.MonkeyPatch):
        """Valor inválido em WHISPER_MODEL deve resultar no uso do modelo padrão 'small'."""
        monkeypatch.setenv("WHISPER_MODEL", "invalid_model")

        mock_whisper = MagicMock()
        with patch(WHISPER_MODEL_PATH, return_value=mock_whisper) as mock_cls:
            service = TranscriptionService()
            service.load_model()

            mock_cls.assert_called_once_with(DEFAULT_MODEL, device="cpu", compute_type="int8")

    def test_load_model_failure_raises_runtime_error(
        self, caplog: pytest.LogCaptureFixture
    ):
        """Quando WhisperModel levanta Exception, deve ser convertida para RuntimeError e logada."""
        with patch(WHISPER_MODEL_PATH, side_effect=Exception("falha de GPU")):
            service = TranscriptionService()

            with caplog.at_level(logging.ERROR, logger="app.services.transcription_service"):
                with pytest.raises(RuntimeError, match="Falha ao carregar o modelo"):
                    service.load_model()

        # Verifica que o erro foi logado
        assert any(
            "Falha ao carregar" in record.message for record in caplog.records
        )

    def test_load_model_no_env_var_uses_default(self, monkeypatch: pytest.MonkeyPatch):
        """Sem WHISPER_MODEL definido, deve usar o valor padrão 'small'."""
        monkeypatch.delenv("WHISPER_MODEL", raising=False)

        mock_whisper = MagicMock()
        with patch(WHISPER_MODEL_PATH, return_value=mock_whisper) as mock_cls:
            service = TranscriptionService()
            service.load_model()

            mock_cls.assert_called_once_with(DEFAULT_MODEL, device="cpu", compute_type="int8")


# ---------------------------------------------------------------------------
# transcribe
# ---------------------------------------------------------------------------


class TestTranscribe:
    def test_transcribe_no_model_raises_runtime_error(self):
        """Chamar transcribe sem carregar o modelo deve levantar RuntimeError."""
        service = TranscriptionService()

        with pytest.raises(RuntimeError, match="Modelo não disponível"):
            service.transcribe("/path/to/audio.mp3")

    def test_transcribe_corrupted_audio_raises_value_error(self):
        """Exception genérica do modelo deve ser convertida para ValueError."""
        mock_model = MagicMock()
        mock_model.transcribe.side_effect = Exception("codec error")

        with patch(WHISPER_MODEL_PATH, return_value=mock_model):
            service = TranscriptionService()
            service.load_model()

            with pytest.raises(ValueError, match="Áudio indecodificável"):
                service.transcribe("/path/to/corrupted.mp3")

    def test_transcribe_runtime_error_propagates(self):
        """RuntimeError levantada pelo modelo deve ser re-levantada sem alteração."""
        mock_model = MagicMock()
        mock_model.transcribe.side_effect = RuntimeError("falha interna do modelo")

        with patch(WHISPER_MODEL_PATH, return_value=mock_model):
            service = TranscriptionService()
            service.load_model()

            with pytest.raises(RuntimeError, match="falha interna do modelo"):
                service.transcribe("/path/to/audio.wav")

    def test_transcribe_returns_concatenated_text(self):
        """Resultado deve ser a concatenação de segment.text de todos os segmentos."""
        segments = [
            SimpleNamespace(text="Olá, "),
            SimpleNamespace(text="mundo"),
            SimpleNamespace(text="!"),
        ]
        mock_model = MagicMock()
        mock_model.transcribe.return_value = (iter(segments), None)

        with patch(WHISPER_MODEL_PATH, return_value=mock_model):
            service = TranscriptionService()
            service.load_model()

            result = service.transcribe("/path/to/audio.wav")

        assert result == "Olá, mundo!"

    def test_transcribe_empty_segments_returns_empty_string(self):
        """Lista vazia de segmentos deve retornar string vazia."""
        mock_model = MagicMock()
        mock_model.transcribe.return_value = (iter([]), None)

        with patch(WHISPER_MODEL_PATH, return_value=mock_model):
            service = TranscriptionService()
            service.load_model()

            result = service.transcribe("/path/to/audio.wav")

        assert result == ""

    def test_transcribe_single_segment(self):
        """Segmento único deve retornar apenas seu texto."""
        segments = [SimpleNamespace(text="Transcrição completa.")]
        mock_model = MagicMock()
        mock_model.transcribe.return_value = (iter(segments), None)

        with patch(WHISPER_MODEL_PATH, return_value=mock_model):
            service = TranscriptionService()
            service.load_model()

            result = service.transcribe("/path/to/audio.flac")

        assert result == "Transcrição completa."

    def test_transcribe_uses_portuguese_language_and_transcribe_task(self):
        """O modelo deve receber language="pt" e task="transcribe"."""
        audio_path = "/path/to/audio.ogg"
        mock_model = MagicMock()
        mock_model.transcribe.return_value = (
            iter([SimpleNamespace(text="Vou fazer o teste aqui.")]),
            None,
        )

        with patch(WHISPER_MODEL_PATH, return_value=mock_model):
            service = TranscriptionService()
            service.load_model()

            result = service.transcribe(audio_path)

        mock_model.transcribe.assert_called_once_with(
            audio_path, language="pt", task="transcribe"
        )
        assert result == "Vou fazer o teste aqui."


# ---------------------------------------------------------------------------
# is_available
# ---------------------------------------------------------------------------


class TestIsAvailable:
    def test_is_available_false_before_load(self):
        """is_available deve ser False antes de chamar load_model."""
        service = TranscriptionService()
        assert service.is_available is False

    def test_is_available_true_after_load(self):
        """is_available deve ser True após load_model bem-sucedido."""
        mock_model = MagicMock()

        with patch(WHISPER_MODEL_PATH, return_value=mock_model):
            service = TranscriptionService()
            service.load_model()

        assert service.is_available is True

    def test_is_available_remains_false_after_failed_load(self):
        """Após falha no load_model, is_available deve continuar False."""
        with patch(WHISPER_MODEL_PATH, side_effect=Exception("falha")):
            service = TranscriptionService()

            with pytest.raises(RuntimeError):
                service.load_model()

        assert service.is_available is False
