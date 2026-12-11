import React, { useEffect, useState } from 'react';
import { apiFetch } from '../api/client';

export default function AuthImage({ src, alt, className = '', fallback = null }) {
  const [objectUrl, setObjectUrl] = useState(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    if (!src) return;
    let active = true;
    let createdUrl = null;
    setFailed(false);

    (async () => {
      try {
        const resp = await apiFetch(src);
        if (!resp.ok) {
          if (active) setFailed(true);
          return;
        }
        const blob = await resp.blob();
        createdUrl = URL.createObjectURL(blob);
        if (active) {
          setObjectUrl(createdUrl);
        } else {
          URL.revokeObjectURL(createdUrl);
        }
      } catch {
        if (active) setFailed(true);
      }
    })();

    return () => {
      active = false;
      if (createdUrl) {
        URL.revokeObjectURL(createdUrl);
      }
    };
  }, [src]);

  if (failed) {
    return fallback || <div className={`bg-slate-900 flex items-center justify-center text-[10px] text-slate-600 ${className}`}>Unavailable</div>;
  }

  if (!objectUrl) {
    return <div className={`bg-slate-900 animate-pulse ${className}`} />;
  }

  return <img src={objectUrl} alt={alt} className={className} />;
}
