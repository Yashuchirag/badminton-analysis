import { useRef, useState, useEffect, useMemo } from 'react';
import {
  View,
  StyleSheet,
  Image,
  PanResponder,
  Dimensions,
  Text,
  TouchableOpacity,
  ActivityIndicator,
} from 'react-native';

import { API_BASE } from '@/lib/config';
import { colors, fonts, spacing } from '@/lib/theme';

type Point = { x: number; y: number };

interface CornerPickerProps {
  jobId: string;
  frameWidth: number;
  frameHeight: number;
  cornersGuess: number[][]; // native pixel space, TL, TR, BR, BL
  message?: string;
  onSubmitted: () => void;
}

const HANDLE_SIZE = 28;
const LABELS = ['TL', 'TR', 'BR', 'BL'];

export default function CornerPicker({
  jobId,
  frameWidth,
  frameHeight,
  cornersGuess,
  message,
  onSubmitted,
}: CornerPickerProps) {
  const displayWidth = Math.min(Dimensions.get('window').width - spacing(5), 480);
  const displayHeight = displayWidth * (frameHeight / frameWidth);
  const scaleX = displayWidth / frameWidth;
  const scaleY = displayHeight / frameHeight;

  const [positions, setPositions] = useState<Point[]>(() =>
    cornersGuess.map(([x, y]) => ({ x: x * scaleX, y: y * scaleY }))
  );
  const positionsRef = useRef<Point[]>(positions);
  const startRef = useRef<Point[]>(positions);
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    positionsRef.current = positions;
  }, [positions]);

  const clamp = (v: number, max: number) => Math.max(0, Math.min(max, v));

  const panResponders = useMemo(
    () =>
      [0, 1, 2, 3].map((i) =>
        PanResponder.create({
          onStartShouldSetPanResponder: () => true,
          onMoveShouldSetPanResponder: () => true,
          onPanResponderGrant: () => {
            startRef.current[i] = positionsRef.current[i];
          },
          onPanResponderMove: (_evt, gesture) => {
            const start = startRef.current[i];
            const next = {
              x: clamp(start.x + gesture.dx, displayWidth),
              y: clamp(start.y + gesture.dy, displayHeight),
            };
            setPositions((prev) => {
              const updated = [...prev];
              updated[i] = next;
              return updated;
            });
          },
        })
      ),
    [displayWidth, displayHeight]
  );

  const submit = async () => {
    if (submitting) return;
    setSubmitting(true);
    try {
      const corners = positions.map((p) => [p.x / scaleX, p.y / scaleY]);
      const res = await fetch(`${API_BASE}/job-corners/${jobId}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ corners }),
      });
      if (!res.ok) throw new Error('Failed to submit corners');
      onSubmitted();
    } catch (err) {
      console.error(err);
      setSubmitting(false);
    }
  };

  return (
    <View style={styles.container}>
      <Text style={styles.title}>Confirm court corners</Text>
      <Text style={styles.subtitle}>
        {message || 'Drag each handle onto a corner of the court.'}
      </Text>

      <View style={[styles.frame, { width: displayWidth, height: displayHeight }]}>
        <View style={[styles.imageClip, { width: displayWidth, height: displayHeight }]}>
          <Image
            source={{ uri: `${API_BASE}/job-calib-frame/${jobId}` }}
            style={{ width: displayWidth, height: displayHeight }}
            resizeMode="stretch"
          />
        </View>

        {[0, 1, 2, 3].map((i) => {
          const a = positions[i];
          const b = positions[(i + 1) % 4];
          const dx = b.x - a.x;
          const dy = b.y - a.y;
          const distance = Math.sqrt(dx * dx + dy * dy);
          const angle = Math.atan2(dy, dx);
          return (
            <View
              key={`line-${i}`}
              pointerEvents="none"
              style={[
                styles.line,
                {
                  left: a.x,
                  top: a.y - 1,
                  width: distance,
                  transform: [
                    { translateX: -distance / 2 },
                    { rotate: `${angle}rad` },
                    { translateX: distance / 2 },
                  ],
                },
              ]}
            />
          );
        })}

        {positions.map((p, i) => (
          <View
            key={`handle-${i}`}
            {...panResponders[i].panHandlers}
            style={[
              styles.handle,
              { left: p.x - HANDLE_SIZE / 2, top: p.y - HANDLE_SIZE / 2 },
            ]}
          >
            <Text style={styles.handleLabel}>{LABELS[i]}</Text>
          </View>
        ))}
      </View>

      <TouchableOpacity
        style={[styles.confirmButton, submitting && styles.confirmButtonDisabled]}
        onPress={submit}
        disabled={submitting}
        activeOpacity={0.85}
      >
        {submitting ? (
          <ActivityIndicator color={colors.ctaText} size="small" />
        ) : (
          <Text style={styles.confirmText}>Confirm corners</Text>
        )}
      </TouchableOpacity>
    </View>
  );
}

const styles = StyleSheet.create({
  container: { alignItems: 'center', paddingVertical: spacing(2) },
  title: {
    fontFamily: fonts.heading,
    fontSize: 20,
    color: colors.textPrimary,
    marginBottom: spacing(0.5),
  },
  subtitle: {
    fontFamily: fonts.body,
    fontSize: 13,
    color: colors.textMuted,
    textAlign: 'center',
    marginBottom: spacing(2),
    paddingHorizontal: spacing(2),
  },
  frame: {
    position: 'relative',
    marginBottom: spacing(2),
  },
  imageClip: {
    position: 'absolute',
    top: 0,
    left: 0,
    borderRadius: 12,
    overflow: 'hidden',
    backgroundColor: '#000',
  },
  line: {
    position: 'absolute',
    height: 2,
    backgroundColor: colors.accent,
  },
  handle: {
    position: 'absolute',
    width: HANDLE_SIZE,
    height: HANDLE_SIZE,
    borderRadius: HANDLE_SIZE / 2,
    backgroundColor: colors.accentDim,
    borderWidth: 2,
    borderColor: colors.accent,
    justifyContent: 'center',
    alignItems: 'center',
  },
  handleLabel: {
    fontFamily: fonts.mono,
    fontSize: 9,
    color: colors.textPrimary,
  },
  confirmButton: {
    flexDirection: 'row',
    height: 52,
    width: '100%',
    borderRadius: 14,
    backgroundColor: colors.ctaBackground,
    borderWidth: 1,
    borderColor: colors.ctaBorder,
    justifyContent: 'center',
    alignItems: 'center',
  },
  confirmButtonDisabled: {
    opacity: 0.6,
  },
  confirmText: {
    fontFamily: fonts.bodyBold,
    fontSize: 16,
    color: colors.ctaText,
  },
});
