"""The voice turn pipeline — the logic that deliberately lives on aragon.

    wake → VAD → STT → resolve identity → send text to brain
         → sentence-chunk the streamed answer → TTS → speaker

Only ``run_text_turn`` is exercised in tests (it needs no hardware): it drives
the brain client and the sentence chunker and hands each finished sentence to a
sink. ``run_voice_turn`` / ``listen_loop`` add the mic + engines on top and run
on the aragon device.
"""
from __future__ import annotations

import logging
from typing import Callable

from . import audio
from .config import LexiConfig
from .engines.registry import Engines
from .engines.wake_check import WakeCheck
from .history import ConversationLog
from .identity import IdentityResolver
from .intents import match_media_intent, match_recording_intent
from .light_sync import LightSync, match_light_sync_intent
from .lights import LightIntent, LightRouter, match_light_intent, summarize
from .media import MediaError, MediaPlayer
from .obrenna_client import BrainAuthError, BrainUnreachable, ObrennaClient
from .recording import Recorder
from .recording.recording_types import DND_SESSION
from .session import State, VoiceSession
from .timers import TimerRinger, TimerStore
from .timers.timer_handler import TimerHandler
from .timers.timer_intents import is_silence_request, match_timer_intent
from .weather import is_local_weather_question, spoken_weather

logger = logging.getLogger(__name__)


class VoicePipeline:
    def __init__(
        self,
        cfg: LexiConfig,
        client: ObrennaClient,
        identity: IdentityResolver,
        engines: Engines | None = None,
        session: VoiceSession | None = None,
        media: MediaPlayer | None = None,
        history: ConversationLog | None = None,
        lights: LightRouter | None = None,
        light_sync: LightSync | None = None,
        recorder: Recorder | None = None,
        timers: TimerStore | None = None,
        ringer: TimerRinger | None = None,
    ):
        self._cfg = cfg
        self._client = client
        self._identity = identity
        self._engines = engines
        self._media = media
        self._history = history
        self._lights = lights
        self._light_sync = light_sync
        self._recorder = recorder
        self.session = session or VoiceSession(account_id=identity.account_id())
        self._timers = TimerHandler(timers) if timers is not None else None
        # Quiet from the wake word until that turns out to be a false wake: Lexi has to hear what is said
        self._ringer = ringer or TimerRinger(
            may_sound=lambda: self.session.state == State.IDLE,
            max_seconds=cfg.timers.ring_minutes * 60)
        self._ringer_paused_music = False

    def _log(self, transcript: str, kind: str, detail: dict) -> None:
        if self._history is not None:
            self._history.append(
                transcript, kind, detail,
                chat_id=self.session.chat_id,
                account_id=self.session.account_id,
            )

    # ── core, hardware-free (tested) ─────────────────────────────────────────
    def run_text_turn(
        self,
        text: str,
        *,
        speak: bool = True,
        on_sentence: Callable[[str], None] | None = None,
        on_event: Callable[[dict], None] | None = None,
    ) -> str:
        """Send transcript text to the brain, sentence-chunk the streamed answer,
        and (optionally) speak each sentence as it completes. Returns full text."""
        self.session.set_state(State.THINKING)
        chunker = audio.SentenceChunker()

        def handle_sentence(sentence: str) -> None:
            if on_sentence:
                on_sentence(sentence)
            if speak:
                self.session.set_state(State.SPEAKING)
                self.speak_sentence(sentence)

        def on_token(tok: str) -> None:
            for sentence in chunker.feed(tok):
                handle_sentence(sentence)

        result = self._client.stream_turn(
            text,
            chat_id=self.session.chat_id,
            on_token=on_token,
            on_event=on_event,
        )
        tail = chunker.flush()
        if tail:
            handle_sentence(tail)

        self.session.chat_id = result.chat_id or self.session.chat_id
        self.session.set_state(State.IDLE)
        return result.text

    def speak_sentence(self, sentence: str) -> None:  # pragma: no cover - hardware
        if not self._engines:
            raise RuntimeError("No engines configured; cannot speak.")
        # Strip markdown here rather than in the chunker: the raw text still
        # reaches on_sentence/on_event callers (a UI may want the formatting),
        # but nothing with syntax in it ever reaches the speech engine.
        spoken = audio.strip_markdown(sentence)
        if not spoken:
            return
        for pcm in self._engines.tts.synthesize(spoken):
            audio.play_pcm(pcm, self._engines.tts.sample_rate)

    def _maybe_resume_music(self, resume_after: bool) -> None:
        if resume_after and self._media is not None:
            self._media.resume()

    # ── mic-driven (aragon device) ───────────────────────────────────────────
    def run_voice_turn(
        self, *, speak: bool = True, wake_check: WakeCheck | None = None
    ) -> str:  # pragma: no cover - hardware
        if not self._engines:
            raise RuntimeError("No engines configured; cannot capture/transcribe.")
        # The wake word just fired. PAUSE any music (don't kill it): a paused
        # track leaves the room quiet so STT is clean, and lets us skip/resume it
        # afterwards instead of losing the queue. resume_after tracks whether we
        # owe it a resume once the turn is done.
        resume_after = False
        if self._media is not None and self._media.is_playing:
            self._media.pause()
            resume_after = True
        self.session.set_state(State.LISTENING)
        pcm = audio.record_until_silence(self._cfg.engines.sample_rate, self._engines.vad)
        being_recorded = self._recorder is not None and self._recorder.is_open and not self._recorder.is_paused
        false_wake = wake_check is not None and not wake_check.is_confirmed()
        transcript = ""
        if not false_wake or being_recorded:
            transcript = self._engines.stt.transcribe(pcm, self._cfg.engines.sample_rate)
            logger.info("Transcript: %s", transcript)
        if false_wake:
            # Nobody spoke to Lexi. During a recording it is talk at the table, which this turn kept from the recorder.
            if transcript.strip():
                self._recorder.add_spoken_text(transcript)
            transcript = ""
        was_ringing = not false_wake and self._ringer.is_ringing
        if was_ringing:
            # Whoever talks to Lexi has heard the timer, whatever they say. From here on this turn looks after the music.
            self._ringer.stop()
            self._ringer_paused_music = False
            if is_silence_request(transcript):
                self._log(transcript, "timer", {"action": "silence"})
                transcript = ""
        if not transcript.strip():
            if not self._ringer.is_ringing:
                self._maybe_resume_music(resume_after)
            self.session.set_state(State.IDLE)
            return ""
        # Long recordings ("start the session", "end the session"). First, because "pause the recording" must not
        # pause the music.
        recording_action = match_recording_intent(transcript)
        if recording_action is not None:
            # Everybody must hear that they are being recorded, and paused music would mute that on an exclusive device
            if resume_after and not self._cfg.engines.audio_shared and self._media is not None:
                self._media.stop()
                resume_after = False
            reply = self._handle_recording_intent(recording_action, speak=speak)
            self._log(transcript, "recording", {"action": recording_action, "result": reply})
            self._maybe_resume_music(resume_after)
            self.session.set_state(State.IDLE)
            return reply
        # Timers, before media: "stop the timer" must not stop the music.
        timer_intent = match_timer_intent(transcript, self._timers.has_timers) if self._timers is not None else None
        if timer_intent is not None:
            reply = self._timers.handle(timer_intent, just_silenced=was_ringing)
            # As with lights: a paused mpv would mute this on an exclusive audio device
            if speak and (self._cfg.engines.audio_shared or not resume_after):
                try:
                    self.speak_sentence(reply)
                except Exception as exc:  # noqa: BLE001 - a TTS hiccup must not undo the change
                    logger.warning("timer confirmation TTS skipped: %s", exc)
            self._log(transcript, "timer", {"action": timer_intent.action, "result": reply})
            self._maybe_resume_music(resume_after)
            self.session.set_state(State.IDLE)
            return reply
        # Before the other light commands: "turn off the light sync" must not turn the lights off.
        sync_wanted = match_light_sync_intent(transcript) if self._light_sync is not None else None
        if sync_wanted is not None:
            confirm = speak and (self._cfg.engines.audio_shared or not resume_after)
            reply = self._handle_light_sync_intent(sync_wanted, speak=confirm)
            self._log(transcript, "light sync", {"on": sync_wanted, "result": reply})
            self._maybe_resume_music(resume_after)
            self.session.set_state(State.IDLE)
            return reply
        # Light commands ("turn on the lamp", "make it blue") are local too, and are
        # matched BEFORE media because "put on …" is also a media phrase. Lights
        # don't touch the music, so it resumes afterwards.
        if self._lights is not None:
            light_intent = match_light_intent(
                transcript, self._lights.inventory,
                has_recent=self._lights.has_recent(),
                step=self._cfg.lights.brightness_step,
            )
            if light_intent is not None:
                # On an exclusive audio device a paused mpv would mute the spoken
                # confirmation, so in that case the lights change silently.
                confirm = speak and (self._cfg.engines.audio_shared or not resume_after)
                reply, detail = self._handle_light_intent(light_intent, speak=confirm)
                self._log(transcript, "lights", detail)
                self._maybe_resume_music(resume_after)
                self.session.set_state(State.IDLE)
                return reply
        # Media commands ("play …", "stop", "skip", "live stream") are handled
        # locally — no brain — so music works even when alison is offline. A media
        # command manages playback itself, so we never resume the old track after it.
        if self._media is not None and self._media.enabled:
            intent = match_media_intent(transcript)
            if intent is not None:
                label = self._handle_media_intent(intent, speak=speak)
                self._log(transcript, "media", {
                    "action": intent.get("action"),
                    "query": intent.get("query"),
                    "shuffle": intent.get("shuffle"),
                    "result": label,
                })
                return label
        # Not a command, so during a recording this may well be talk at the table that woke Lexi by accident. This
        # turn held the microphone, so its words would otherwise be missing from the transcript.
        if being_recorded:
            self._recorder.add_spoken_text(transcript)
        # A chat turn needs to speak the reply. On an exclusive audio device a
        # paused mpv would mute TTS, so unless the OS mixes them we must stop the
        # music (and can't resume it); with shared audio we speak over it + resume.
        if resume_after and not self._cfg.engines.audio_shared and self._media is not None:
            self._media.stop()
            resume_after = False
        # Weather at the player's own weather place comes from Lexicon, so it works while the brain is off. When
        # Lexicon can't answer, or the weather is turned off, the brain gets the question as before.
        weather_reply = None
        if self._media is not None and self._media.enabled and is_local_weather_question(transcript):
            self.session.set_state(State.THINKING)
            weather_reply = spoken_weather(self._media.lexicon_json, transcript)
        if weather_reply is not None:
            if speak:
                self.session.set_state(State.SPEAKING)
                try:
                    self.speak_sentence(weather_reply)
                except Exception as exc:  # noqa: BLE001 - TTS best-effort
                    logger.warning("weather TTS skipped: %s", exc)
            self._log(transcript, "weather", {"reply": weather_reply})
            self._maybe_resume_music(resume_after)
            self.session.set_state(State.IDLE)
            return weather_reply
        # The brain (alison) is usually OFF. A chat turn that can't reach it must
        # degrade gracefully — say so and keep listening — NOT crash the loop.
        try:
            reply = self.run_text_turn(transcript, speak=speak)
        except (BrainUnreachable, BrainAuthError) as exc:
            logger.warning("brain unavailable: %s", exc)
            if speak and not being_recorded:  # don't interrupt the table to say nothing can be done
                try:
                    self.speak_sentence("Sorry, the brain is offline right now.")
                except Exception:  # noqa: BLE001 - TTS best-effort
                    pass
            self._log(transcript, "error", {"error": str(exc)})
            self._maybe_resume_music(resume_after)
            self.session.set_state(State.IDLE)
            return ""
        self._log(transcript, "chat", {"reply": reply})
        self._maybe_resume_music(resume_after)
        return reply

    def _ring_finished_timers(self) -> None:
        """Called by the listening loop, many times a second."""
        if self._timers is None:
            return
        announcement = self._timers.take_announcement()
        if announcement:
            if self._media is not None and self._media.is_playing and not self._media.is_paused:
                self._media.pause()
                self._ringer_paused_music = True
            self._ringer.stop()
            try:
                self.speak_sentence(announcement)
            except Exception as exc:  # noqa: BLE001 - then the chimes alone have to do
                logger.warning("could not say: %s (%s)", announcement, exc)
            self._ringer.start()
            logger.info("Timer is ringing: %s", announcement)
        elif self._ringer.has_rung_long_enough:
            logger.info("Nobody stopped the timer; giving up.")
            self._ringer.stop()
            if self._ringer_paused_music and self._media is not None:
                self._media.resume()
            self._ringer_paused_music = False

    def _handle_recording_intent(self, action: str, *, speak: bool) -> str:
        """Start, pause, resume or end the recording and say what happened. Everybody at the table hears it, which is
        also how they know they are being recorded."""
        reply = self._change_recording(action)
        if speak:
            try:
                self.speak_sentence(reply)
            except Exception as exc:  # noqa: BLE001 - a TTS hiccup must not undo the change
                logger.warning("recording confirmation TTS skipped: %s", exc)
        return reply

    def _change_recording(self, action: str) -> str:
        recorder = self._recorder
        if recorder is None:
            return "Sorry, I can't record on this device."
        if action == "start":
            if recorder.is_paused:
                recorder.resume()
                return "Okay, recording again."
            if recorder.is_open:
                return "I'm already recording."
            if not recorder.has_enough_disk_space():
                return "Sorry, I don't have enough storage left to record."
            recorder.start(DND_SESSION)
            wake_phrase = self._cfg.engines.wake_model.replace("_", " ")
            return (f"Okay, I'm recording this {DND_SESSION.spoken_name}. "
                    f"Say {wake_phrase}, end the session, when you're done.")
        if not recorder.is_open:
            return "I'm not recording anything."
        if action == "pause":
            if recorder.is_paused:
                return "It's already paused."
            recorder.pause()
            return "Okay, I stopped listening. Say resume the session to go on."
        if action == "resume":
            if not recorder.is_paused:
                return "I'm already recording."
            recorder.resume()
            return "Okay, recording again."
        recorder.end()
        return "Okay, the recording is done. I'll write the summary when the brain is available."

    def _handle_light_sync_intent(self, on: bool, *, speak: bool) -> str:
        assert self._light_sync is not None
        self.session.set_state(State.THINKING)
        try:
            self._light_sync.turn(on)
            reply = "Okay, the lights follow my music." if on else "Okay, the lights stopped following the music."
        except MediaError as exc:
            logger.warning("light sync %s failed: %s", "on" if on else "off", exc)
            reply = "Sorry, I couldn't change the light sync."
        if speak:
            try:
                self.speak_sentence(reply)
            except Exception as exc:  # noqa: BLE001 - a TTS hiccup must not undo the change
                logger.debug("light sync confirmation TTS skipped: %s", exc)
        return reply

    def _handle_light_intent(self, intent: LightIntent, *, speak: bool) -> tuple[str, dict]:
        """Run a light command and say the outcome. Returns (reply, log detail).
        The bridge-or-direct choice lives in the router; a failure is spoken, never
        raised, so a dead bulb can't take the voice loop down."""
        assert self._lights is not None
        router = self._lights
        targets = intent.targets or router.last_targets  # "it" → the lights used last
        if targets is None:
            reply, detail = "Which light?", {"action": "lights", "result": "no target"}
        else:
            self.session.set_state(State.THINKING)
            result = router.execute(targets.ids, intent.command)
            router.remember(targets)
            reply = summarize(router.inventory, intent.command, result)
            detail = {
                "action": "lights",
                "targets": list(targets.ids),
                "command": intent.command.to_payload(),
                "via": result.via,
                "errors": result.errors,
                "result": reply,
            }
            logger.info("lights %s -> %s via=%s errors=%s", list(targets.ids),
                        intent.command.to_payload(), result.via, result.errors)
        if speak:
            try:
                self.speak_sentence(reply)
            except Exception as exc:  # noqa: BLE001 - a TTS hiccup must not undo the change
                logger.debug("light confirmation TTS skipped: %s", exc)
        return reply, detail

    def _handle_media_intent(self, intent: dict, *, speak: bool) -> str:  # pragma: no cover - hardware
        """Play / stop / skip music (single track, playlist, or the communal live
        stream) from Lexicon on the Pi. Music was paused on wake; every branch here
        either resumes it (skip), halts it, or starts fresh — never leaves it paused."""
        assert self._media is not None
        action = intent.get("action")
        logger.info("media intent=%s query=%r shuffle=%s",
                    action, intent.get("query"), intent.get("shuffle"))

        def say(msg: str) -> None:
            # Fail-safe: on an exclusive audio device a paused mpv can block TTS
            # (e.g. the "Skipping." confirmation). A spoken-confirmation hiccup
            # must never break the actual media command, so swallow it.
            if speak and msg:
                try:
                    self.speak_sentence(msg)
                except Exception as exc:  # noqa: BLE001 - TTS/device best-effort
                    logger.debug("media confirmation TTS skipped: %s", exc)

        def done(ret: str = "") -> str:
            self.session.set_state(State.IDLE)
            return ret

        # "skip"/"next" must NOT stop playback — it advances within it. During the
        # communal live stream, skipping is a vote; otherwise it's a local queue skip.
        if action == "next":
            if self._media.livestream_active:
                try:
                    self._media.livestream_skip()
                    say("Voting to skip.")
                except MediaError as exc:
                    logger.warning("livestream skip failed: %s", exc)
                    say("Sorry, I couldn't skip.")
                # The driver thread plays the next track (unpaused); no resume here.
            elif self._media.is_playing:
                self._media.next()
                say("Skipping.")
            else:
                say("Nothing is playing.")
            return done()

        # Every remaining action starts fresh or halts, so release the paused track.
        self._media.stop()

        if action == "stop":
            say("Okay, stopped.")
            return done()

        if action == "livestream":
            say("Joining the live stream.")
            try:
                self._media.play_livestream()
            except MediaError as exc:
                logger.warning("livestream join failed: %s", exc)
                say("Sorry, the live stream isn't playing anything right now.")
                return done()
            return done("live stream")

        if action == "play_playlist":
            try:
                if intent.get("all"):
                    ids, label = self._media.all_music_ids(), "your music"
                else:
                    name = intent.get("query") or ""
                    pl = self._media.find_playlist(name)
                    if not pl:
                        say(f"I couldn't find a playlist called {name}.")
                        return done()
                    ids = self._media.playlist_media_ids(pl.get("id"))
                    label = pl.get("name") or name
            except MediaError as exc:
                logger.warning("playlist lookup failed: %s", exc)
                say("Sorry, I couldn't reach the music library.")
                return done()
            if not ids:
                say(f"There's nothing to play in {label}.")
                return done()
            shuffle = bool(intent.get("shuffle"))
            say(f"{'Shuffling' if shuffle else 'Playing'} {label}.")
            try:
                self._media.play_many(ids, shuffle=shuffle)
            except MediaError as exc:
                logger.warning("play_many failed: %s", exc)
                say("Sorry, I couldn't play that.")
            return done(label)

        # action == "play" (single track): exact search, then fuzzy fallback for
        # when Whisper mis-hears the title.
        query = intent.get("query", "")
        try:
            chosen = self._media.pick(self._media.search(query)) or self._media.fuzzy_find(query)
        except MediaError as exc:
            logger.warning("media search failed: %s", exc)
            say("Sorry, I couldn't reach the music library.")
            return done()
        if not chosen or chosen.get("id") is None:
            say(f"I couldn't find {query} in your library.")
            return done()
        title = chosen.get("title") or query
        say(f"Playing {title}.")
        try:
            self._media.play(int(chosen["id"]))
        except MediaError as exc:
            logger.warning("media play failed: %s", exc)
            say("Sorry, I couldn't play that.")
        return done(title)

    def listen_loop(self) -> None:  # pragma: no cover - hardware
        """Wake-word gated loop: wait for the wake word, then handle one turn.

        The wake-listen stream is opened and CLOSED around each detection so that
        ``run_voice_turn`` can open the mic itself. A single-capture USB mic (the
        M3) cannot be opened twice at once — doing so is PortAudio error -9985
        ("Device unavailable"). After the turn we reset the wake model so audio
        left in its buffer can't immediately re-trigger it.
        """
        if not self._engines:
            raise RuntimeError("No engines configured; cannot listen.")
        import sounddevice as sd  # noqa: PLC0415

        sr = self._cfg.engines.sample_rate
        wake = self._engines.wake
        wake_check = self._engines.wake_check
        frame_len = int(sr * 0.08)  # 80 ms, openWakeWord's expected frame size
        logger.info("Listening for wake word...")
        while True:
            detected = False
            with sd.RawInputStream(
                samplerate=sr, channels=1, dtype="int16", blocksize=frame_len
            ) as stream:
                while True:
                    data, _ = stream.read(frame_len)
                    try:
                        self._ring_finished_timers()
                    except Exception:  # noqa: BLE001 - keep the appliance alive
                        logger.exception("could not ring the timer")
                    if self._recorder is not None:
                        self._recorder.add_audio_frame(bytes(data))
                        announcement = self._recorder.take_announcement()
                        if announcement:
                            try:
                                self.speak_sentence(announcement)
                            except Exception:  # noqa: BLE001 - keep the appliance alive
                                logger.exception("could not say: %s", announcement)
                    if wake_check is not None:
                        wake_check.add_audio_frame(bytes(data))
                    if wake is None or wake.detect(bytes(data)):
                        detected = True
                        break
            # Stream closed here → the mic is free for run_voice_turn's capture.
            if detected:
                gate = getattr(wake, "gate", None)
                if gate is not None:
                    logger.info("Wake word detected: score %.2f over %d frames.",
                                gate.last_peak, gate.last_frames)
                else:
                    logger.info("Wake word detected.")
                # The always-on loop must outlive any single turn. run_voice_turn
                # already handles a missing brain; this catches anything else
                # (audio glitch, network blip) so Lexi keeps listening.
                try:
                    if wake_check is not None:
                        wake_check.start()
                    self.run_voice_turn(speak=True, wake_check=wake_check)
                except Exception:  # noqa: BLE001 - keep the appliance alive
                    logger.exception("voice turn failed; continuing to listen")
                    self.session.set_state(State.IDLE)  # or a timer would stay quiet
                if wake is not None:
                    wake.reset()
                logger.info("Listening for wake word...")
