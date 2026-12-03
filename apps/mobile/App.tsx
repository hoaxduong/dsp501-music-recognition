import { Asset } from "expo-asset";
import {
  RecordingPresets,
  requestRecordingPermissionsAsync,
  setAudioModeAsync,
  useAudioRecorder,
} from "expo-audio";
import { getDocumentAsync } from "expo-document-picker";
import { File, Paths } from "expo-file-system";
import { StatusBar } from "expo-status-bar";
import { useEffect, useRef, useState } from "react";
import { ActivityIndicator, Pressable, ScrollView, StyleSheet, Text, View } from "react-native";
import { SafeAreaProvider, SafeAreaView } from "react-native-safe-area-context";
import { WebView } from "react-native-webview";
import type { WebViewMessageEvent } from "react-native-webview";
import engineDocument from "./src/engine-document";

const RECORD_SECONDS = 10;
const MAX_AUDIO_BYTES = 20 * 1024 * 1024;
const TRANSFER_CHARS = 128 * 1024;
const engineSource = { html: engineDocument };
const recordingIndex = require("./assets/recording-index.bin");
const waveHeights = [7, 11, 20, 14, 31, 23, 39, 26, 48, 34, 18];
const recordMark = [15, 26, 40, 28, 17];
const colors = {
  background: "#101411",
  surface: "#191f1a",
  border: "#303a31",
  ink: "#f5f8ed",
  muted: "#b3beb0",
  accent: "#d9fb82",
  onAccent: "#17210b",
};

type Result = {
  seconds: number;
  tokens: number;
  match: { title: string; seconds: number } | null;
};

type EngineMessage =
  | { type: "boot" }
  | { type: "ready"; recordings: number }
  | { type: "result"; result: Result }
  | { type: "error"; message: string };

function RecordingScreen() {
  const engine = useRef<WebView<unknown>>(null);
  const timeout = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const countdown = useRef<ReturnType<typeof setInterval> | undefined>(undefined);
  const recorder = useAudioRecorder(RecordingPresets.HIGH_QUALITY);
  const [recordings, setRecordings] = useState(0);
  const [status, setStatus] = useState("Loading the recording index…");
  const [working, setWorking] = useState(false);
  const [secondsRemaining, setSecondsRemaining] = useState<number | null>(null);
  const [result, setResult] = useState<Result | null>(null);

  useEffect(() => () => {
    clearTimeout(timeout.current);
    clearInterval(countdown.current);
  }, []);

  function showError(error: unknown) {
    clearTimeout(timeout.current);
    setWorking(false);
    setStatus(error instanceof Error ? error.message : "Could not analyze the audio.");
  }

  function awaitEngine() {
    clearTimeout(timeout.current);
    timeout.current = setTimeout(() => {
      setRecordings(0);
      showError(new Error("The audio engine did not respond. Please reopen the app."));
    }, 30_000);
  }

  async function sendFile(file: File, kind: "index" | "audio") {
    const size = file.size;
    if (!size) throw new Error("The file is empty or cannot be read.");
    if (kind === "audio" && size > MAX_AUDIO_BYTES) {
      throw new Error("Choose a file up to 20 MB.");
    }
    const data = await file.base64();
    const view = engine.current;
    if (!view) throw new Error("The audio engine is unavailable.");
    awaitEngine();
    view.injectJavaScript(`window.dspBegin("${kind}", ${size}); true;`);
    for (let offset = 0; offset < data.length; offset += TRANSFER_CHARS) {
      const chunk = data.slice(offset, offset + TRANSFER_CHARS);
      view.injectJavaScript(`window.dspAppend(${JSON.stringify(chunk)}); true;`);
    }
    view.injectJavaScript("window.dspFinish(); true;");
  }

  async function engineMessage(event: WebViewMessageEvent) {
    try {
      const message = JSON.parse(event.nativeEvent.data) as EngineMessage;
      if (message.type === "boot") {
        setRecordings(0);
        setStatus("Loading the recording index…");
        const [asset] = await Asset.loadAsync(recordingIndex);
        if (!asset.localUri) throw new Error("The offline recording index is unavailable.");
        await sendFile(new File(asset.localUri), "index");
      } else if (message.type === "ready") {
        clearTimeout(timeout.current);
        setRecordings(message.recordings);
        setStatus("Ready");
        setWorking(false);
      } else if (message.type === "result") {
        clearTimeout(timeout.current);
        setResult(message.result);
        setStatus("Ready");
        setWorking(false);
      } else if (message.type === "error") {
        showError(new Error(message.message));
      }
    } catch (error) {
      showError(error);
    }
  }

  async function analyze(uri: string) {
    const file = new File(uri);
    setResult(null);
    setStatus("Analyzing audio…");
    try {
      await sendFile(file, "audio");
    } finally {
      if (uri.startsWith(Paths.cache.uri) && file.exists) file.delete();
    }
  }

  async function chooseAudio() {
    setWorking(true);
    setStatus("Choose an audio file…");
    try {
      const selection = await getDocumentAsync({ type: "audio/*", copyToCacheDirectory: true });
      if (selection.canceled) {
        setWorking(false);
        setStatus("Ready");
        return;
      }
      await analyze(selection.assets[0].uri);
    } catch (error) {
      showError(error);
    }
  }

  async function recordAudio() {
    setWorking(true);
    setStatus("Waiting for microphone access…");
    try {
      const permission = await requestRecordingPermissionsAsync();
      if (!permission.granted) throw new Error("Allow microphone access to record audio.");
      await setAudioModeAsync({ allowsRecording: true, playsInSilentMode: true });
      try {
        await recorder.prepareToRecordAsync();
        recorder.record({ forDuration: RECORD_SECONDS });
        const deadline = performance.now() + RECORD_SECONDS * 1000;
        setSecondsRemaining(RECORD_SECONDS);
        setStatus("Recording…");
        countdown.current = setInterval(() => {
          setSecondsRemaining(Math.max(0, Math.ceil((deadline - performance.now()) / 1000)));
        }, 100);
        await new Promise<void>(resolve => setTimeout(resolve, RECORD_SECONDS * 1000 + 200));
        if (recorder.isRecording) await recorder.stop();
      } finally {
        clearInterval(countdown.current);
        countdown.current = undefined;
        setSecondsRemaining(null);
        await setAudioModeAsync({ allowsRecording: false, playsInSilentMode: false });
      }
      if (!recorder.uri) throw new Error("The microphone did not produce an audio clip.");
      await analyze(recorder.uri);
    } catch (error) {
      showError(error);
    }
  }

  const disabled = recordings === 0 || working;
  const recording = secondsRemaining !== null;
  const offset = result?.match ? Math.max(0, result.match.seconds) : null;

  return (
    <SafeAreaView style={styles.screen}>
      <StatusBar style="light" />
      <ScrollView style={styles.scroll} contentContainerStyle={styles.content}>
        <View style={styles.header}>
          <Text style={styles.kicker}>DSP501</Text>
          <Text accessibilityRole="header" style={styles.title}>Music Recognition</Text>
          <Text style={styles.description}>Identify music from a short clip.</Text>
        </View>

        <View style={styles.recorder}>
          <Pressable
            accessibilityRole="button"
            accessibilityLabel={recording ? `Recording, ${secondsRemaining} seconds remaining` : "Record audio"}
            accessibilityHint={recording ? undefined : `Records a ${RECORD_SECONDS}-second clip`}
            accessibilityState={{ disabled, busy: working }}
            disabled={disabled}
            onPress={recordAudio}
            style={styles.recordAction}
          >
            {({ pressed }) => (
              <>
                <View style={styles.dial}>
                  <View style={styles.waveform} pointerEvents="none">
                    {[...waveHeights, ...waveHeights.slice().reverse()].map((height, index) => (
                      <View key={index} style={[styles.waveBar, { height }]} />
                    ))}
                  </View>
                  <View style={styles.outerRing}>
                    <View style={styles.innerRing}>
                      <View style={[
                        styles.recordButton,
                        disabled && !recording && styles.recordDisabled,
                        pressed && styles.recordPressed,
                      ]}>
                        {recording ? (
                          <Text style={styles.countdown} maxFontSizeMultiplier={1.3}>
                            {String(secondsRemaining).padStart(2, "0")} s
                          </Text>
                        ) : recordMark.map(height => (
                          <View key={height} style={[styles.recordBar, { height }]} />
                        ))}
                      </View>
                    </View>
                  </View>
                </View>
                <View style={styles.recorderCopy}>
                  <Text style={styles.heading}>Record audio</Text>
                  <Text style={styles.description}>{RECORD_SECONDS}-second clip</Text>
                </View>
              </>
            )}
          </Pressable>
          <View style={styles.status}>
            {working && <ActivityIndicator size="small" color={colors.accent} />}
            <Text
              accessibilityLiveRegion="polite"
              selectable
              style={[styles.statusText, status === "Ready" && styles.readyText]}
            >
              {status}
            </Text>
          </View>
        </View>

        <Pressable
          accessibilityRole="button"
          accessibilityLabel="Choose audio file"
          accessibilityState={{ disabled }}
          disabled={disabled}
          onPress={chooseAudio}
          style={({ pressed }) => [
            styles.fileButton,
            disabled && styles.fileDisabled,
            pressed && styles.filePressed,
          ]}
        >
          <View style={styles.fileIcon}><Text style={styles.fileNote}>♫</Text></View>
          <Text style={styles.fileLabel}>Choose audio file</Text>
          <View style={styles.chevron} />
        </Pressable>

        {result && (
          <View style={styles.result}>
            <Text accessibilityRole="header" style={styles.kicker}>Identification result</Text>
            <Text selectable style={styles.match}>{result.match?.title ?? "No reliable match"}</Text>
            <View style={styles.metrics}>
              <View style={styles.metric}>
                <Text style={styles.metricValue}>{result.seconds.toFixed(2)} s</Text>
                <Text style={styles.metricLabel}>Analyzed</Text>
              </View>
              <View style={styles.metric}>
                <Text style={styles.metricValue}>{result.tokens.toLocaleString()}</Text>
                <Text style={styles.metricLabel}>Spectral peak pairs</Text>
              </View>
              {offset !== null && (
                <View style={styles.metric}>
                  <Text style={styles.metricValue}>{offset.toFixed(2)} s</Text>
                  <Text style={styles.metricLabel}>Estimated start</Text>
                </View>
              )}
            </View>
          </View>
        )}

        <Text style={styles.footer}>
          {recordings ? `${recordings} indexed recordings · ` : ""}On-device recognition
        </Text>
      </ScrollView>
      <View style={styles.engine} accessibilityElementsHidden importantForAccessibility="no-hide-descendants">
        <WebView<unknown>
          ref={engine}
          source={engineSource}
          originWhitelist={["*"]}
          onShouldStartLoadWithRequest={request => !request.url || request.url === "about:blank"}
          onLoadStart={awaitEngine}
          onMessage={engineMessage}
          onError={() => {
            setRecordings(0);
            showError(new Error("Could not start the local audio engine."));
          }}
        />
      </View>
    </SafeAreaView>
  );
}

export default function App() {
  return <SafeAreaProvider><RecordingScreen /></SafeAreaProvider>;
}

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: colors.background },
  scroll: { flex: 1 },
  content: { alignSelf: "center", width: "100%", maxWidth: 540, paddingHorizontal: 22, paddingTop: 24, paddingBottom: 20, gap: 14 },
  header: { gap: 8, paddingBottom: 10 },
  kicker: { color: colors.accent, fontSize: 12, fontWeight: "700", letterSpacing: 2, textTransform: "uppercase" },
  title: { color: colors.ink, fontSize: 38, fontWeight: "800", letterSpacing: -1.7 },
  description: { color: colors.muted, fontSize: 15 },
  recorder: {
    backgroundColor: colors.surface,
    borderColor: colors.border,
    borderWidth: 1,
    borderRadius: 28,
    borderCurve: "continuous",
    paddingHorizontal: 16,
    paddingTop: 22,
    paddingBottom: 18,
    alignItems: "center",
    gap: 12,
  },
  recordAction: { width: "100%", gap: 12 },
  dial: { width: "100%", height: 208, alignItems: "center", justifyContent: "center", overflow: "hidden" },
  waveform: { position: "absolute", width: "100%", flexDirection: "row", alignItems: "center", justifyContent: "space-between" },
  waveBar: { width: 3, borderRadius: 2, backgroundColor: "#43563b" },
  outerRing: {
    width: 190, height: 190, borderRadius: 95, borderWidth: 1, borderColor: "#415139",
    backgroundColor: "#1e291c", alignItems: "center", justifyContent: "center",
  },
  innerRing: {
    width: 152, height: 152, borderRadius: 76, borderWidth: 1, borderColor: "#5e7249",
    backgroundColor: "#283622", alignItems: "center", justifyContent: "center",
  },
  recordButton: {
    width: 114, height: 114, borderRadius: 57, backgroundColor: colors.accent,
    flexDirection: "row", gap: 5, alignItems: "center", justifyContent: "center",
    boxShadow: "0 6px 24px rgba(155, 213, 83, 0.22)",
  },
  recordBar: { width: 4, borderRadius: 2, backgroundColor: colors.onAccent },
  countdown: { color: colors.onAccent, fontSize: 32, fontWeight: "800", fontVariant: ["tabular-nums"] },
  recordDisabled: { backgroundColor: "#8eaa64", boxShadow: "none" },
  recordPressed: { backgroundColor: "#c2eb62" },
  recorderCopy: { alignItems: "center", gap: 4 },
  heading: { color: colors.ink, fontSize: 22, fontWeight: "700", letterSpacing: -0.5 },
  status: { minHeight: 24, flexDirection: "row", justifyContent: "center", alignItems: "center", gap: 8 },
  statusText: { color: colors.muted, fontSize: 13, textAlign: "center", flexShrink: 1 },
  readyText: { color: colors.accent, fontWeight: "600" },
  fileButton: {
    minHeight: 66, flexDirection: "row", alignItems: "center", gap: 12, padding: 12,
    backgroundColor: colors.surface, borderColor: colors.border, borderWidth: 1,
    borderRadius: 20, borderCurve: "continuous",
  },
  filePressed: { backgroundColor: "#263126" },
  fileDisabled: { opacity: 0.75 },
  fileIcon: {
    width: 38, height: 38, borderRadius: 12, borderCurve: "continuous",
    backgroundColor: "#2b3a25", alignItems: "center", justifyContent: "center",
  },
  fileNote: { color: colors.accent, fontSize: 22, includeFontPadding: false },
  fileLabel: { color: colors.ink, fontSize: 16, fontWeight: "600", flex: 1 },
  chevron: {
    width: 8, height: 8, marginRight: 6, borderColor: colors.muted,
    borderTopWidth: 1.5, borderRightWidth: 1.5, transform: [{ rotate: "45deg" }],
  },
  result: {
    gap: 12, padding: 18, backgroundColor: colors.surface, borderWidth: 1,
    borderColor: colors.border, borderRadius: 20, borderCurve: "continuous",
  },
  match: { color: colors.ink, fontSize: 23, fontWeight: "700", letterSpacing: -0.4 },
  metrics: { flexDirection: "row", flexWrap: "wrap", gap: 14, paddingTop: 12, borderTopWidth: 1, borderTopColor: colors.border },
  metric: { gap: 4, flexGrow: 1, flexBasis: 82 },
  metricValue: { color: colors.ink, fontSize: 16, fontWeight: "700", fontVariant: ["tabular-nums"] },
  metricLabel: { color: colors.muted, fontSize: 12 },
  footer: { color: colors.muted, fontSize: 13, textAlign: "center", paddingVertical: 4 },
  engine: { position: "absolute", width: 1, height: 1, opacity: 0 },
});
