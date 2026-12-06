import crypto from 'crypto';
import dotenv from 'dotenv';
import express, { type NextFunction, type Request, type Response } from 'express';
import path from 'path';
import { createServer as createViteServer } from 'vite';
import {
  adviseRouteWithAgent,
  generateNeighbourhoodReport,
  generateStructuredItinerary,
  lookupEmergencyDirectoryWithAgent,
  optimizeBudgetWithAgent,
  orchestrateMultiAgentTask,
  resolvePlaceFallbackWithAgent,
  searchDynamicHotelsWithAgent,
  translateWithAgent,
} from './server/agents.ts';
import {
  convertCurrency,
  DEFAULT_PREFERENCES,
  EXCHANGE_RATES_FROM_USD,
  inferCurrencyFromCountry,
  travelStore,
} from './server/store.ts';
import { EMERGENCY_DIRECTORY } from './src/lib/offlineData.ts';
import type {
  ActiveDestination,
  CountryEmergencyInfo,
  ExpenseCategory,
  LiveWeatherInfo,
  PendingAction,
  SyncQueueItem,
  TravelAlert,
} from './src/types/travel.ts';

dotenv.config();

const PORT = Number(process.env.PORT) || 3000;
const SESSION_SECRET = process.env.SESSION_SECRET || crypto.randomBytes(32).toString('hex');
const DEFAULT_USER_ID = 'usr-demo-traveler';

interface SessionPayload {
  userId: string;
  email: string;
  exp: number;
}

const revokedTokens = new Set<string>();

function signToken(userId: string, email: string): string {
  const payload: SessionPayload = {
    userId,
    email,
    exp: Date.now() + 24 * 60 * 60 * 1000,
  };
  const encoded = Buffer.from(JSON.stringify(payload)).toString('base64url');
  const sig = crypto.createHmac('sha256', SESSION_SECRET).update(encoded).digest('base64url');
  return `${encoded}.${sig}`;
}

function verifyToken(token: string): SessionPayload | null {
  if (!token || revokedTokens.has(token)) return null;
  const parts = token.split('.');
  if (parts.length !== 2) return null;
  const [encoded, sig] = parts;
  const expectedSig = crypto
    .createHmac('sha256', SESSION_SECRET)
    .update(encoded)
    .digest('base64url');
  const sigBuf = Buffer.from(sig);
  const expBuf = Buffer.from(expectedSig);
  if (sigBuf.length !== expBuf.length || !crypto.timingSafeEqual(sigBuf, expBuf)) {
    return null;
  }
  try {
    const payload = JSON.parse(Buffer.from(encoded, 'base64url').toString('utf-8')) as SessionPayload;
    if (payload.exp < Date.now()) return null;
    return payload;
  } catch {
    return null;
  }
}

interface AuthedRequest extends Request {
  userId?: string;
  authToken?: string;
}

function resolveUser(req: AuthedRequest, _res: Response, next: NextFunction): void {
  const header = req.headers.authorization;
  if (header && header.startsWith('Bearer ')) {
    const token = header.slice(7).trim();
    const payload = verifyToken(token);
    if (payload) {
      req.userId = payload.userId;
      req.authToken = token;
      next();
      return;
    }
  }
  req.userId = DEFAULT_USER_ID;
  next();
}

const rateBuckets = new Map<string, { count: number; resetAt: number }>();
function rateLimiter(maxPerMinute: number) {
  return (req: Request, res: Response, next: NextFunction) => {
    const key = `${req.ip || 'local'}:${req.path}`;
    const now = Date.now();
    const bucket = rateBuckets.get(key);
    if (!bucket || bucket.resetAt < now) {
      rateBuckets.set(key, { count: 1, resetAt: now + 60_000 });
      next();
      return;
    }
    if (bucket.count >= maxPerMinute) {
      res.status(429).json({ error: 'Rate limit exceeded. Please wait a moment and try again.' });
      return;
    }
    bucket.count += 1;
    next();
  };
}

function describeWmoCode(code: number): { label: string; isRainy: boolean } {
  if (code === 0) return { label: 'Clear sky', isRainy: false };
  if (code <= 3) return { label: 'Partly cloudy', isRainy: false };
  if (code <= 48) return { label: 'Foggy', isRainy: false };
  if (code <= 67) return { label: 'Rain showers', isRainy: true };
  if (code <= 77) return { label: 'Snow showers', isRainy: true };
  if (code <= 82) return { label: 'Heavy rain showers', isRainy: true };
  return { label: 'Thunderstorm risk', isRainy: true };
}

interface OpenMeteoGeoHit {
  name: string;
  latitude: number;
  longitude: number;
  country?: string;
  country_code?: string;
  admin1?: string;
  timezone?: string;
  population?: number;
}

const geocodeCache = new Map<string, ActiveDestination>();

async function resolvePlaceWorldwide(params: {
  city?: string;
  state?: string;
  country?: string;
  query?: string;
}): Promise<ActiveDestination | null> {
  const city = (params.city || '').trim();
  const state = (params.state || '').trim();
  const country = (params.country || '').trim();
  const query = (params.query || '').trim();

  const cacheKey = `${city.toLowerCase()}|${state.toLowerCase()}|${country.toLowerCase()}|${query.toLowerCase()}`;
  if (!city && !state && !country && !query) return null;
  if (geocodeCache.has(cacheKey)) {
    return geocodeCache.get(cacheKey)!;
  }

  const primaryTerm = city || query || state || country;
  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 4500);
    const url = `https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(primaryTerm)}&count=10&language=en&format=json`;
    const resp = await fetch(url, { signal: controller.signal });
    clearTimeout(timer);

    if (resp.ok) {
      const data = (await resp.json()) as { results?: OpenMeteoGeoHit[] };
      const results = data.results || [];
      if (results.length > 0) {
        const countryLower = country.toLowerCase();
        const stateLower = state.toLowerCase();

        // Score candidates by how closely they match the user's stated country & state
        const scored = results
          .map((hit) => {
            let score = 0;
            const hitCountry = (hit.country || '').toLowerCase();
            const hitState = (hit.admin1 || '').toLowerCase();
            const hitName = (hit.name || '').toLowerCase();
            if (countryLower) {
              if (hitCountry === countryLower || (hit.country_code || '').toLowerCase() === countryLower) {
                score += 100;
              } else if (hitCountry.includes(countryLower) || countryLower.includes(hitCountry)) {
                score += 60;
              } else {
                score -= 50;
              }
            }
            if (stateLower) {
              if (hitState === stateLower) score += 70;
              else if (hitState.includes(stateLower) || stateLower.includes(hitState)) score += 45;
            }
            if (city && hitName === city.toLowerCase()) score += 25;
            if (hit.population) score += Math.min(20, Math.log10(hit.population + 1) * 3);
            return { hit, score };
          })
          .sort((a, b) => b.score - a.score);

        const best = scored[0];
        // Accept best hit unless user specified a country and the top hit actively conflicted
        if (best && (!countryLower || best.score > 0)) {
          const h = best.hit;
          const resolvedCountry = h.country || country || h.name;
          const resolvedState = h.admin1 || state || undefined;
          const resolvedCity = h.name || city || resolvedCountry;
          const displayParts = [resolvedCity, resolvedState, resolvedCountry].filter(
            (p, idx, arr) => Boolean(p) && arr.indexOf(p) === idx
          );
          const resolved: ActiveDestination = {
            city: resolvedCity,
            state: resolvedState,
            country: resolvedCountry,
            countryCode: h.country_code?.toUpperCase(),
            lat: h.latitude,
            lng: h.longitude,
            timezone: h.timezone,
            currency: inferCurrencyFromCountry(h.country_code, resolvedCountry),
            displayName: displayParts.join(', '),
          };
          geocodeCache.set(cacheKey, resolved);
          return resolved;
        }
      }
    }
  } catch (err) {
    console.warn('Open-Meteo geocoder fallback triggered:', err instanceof Error ? err.message : err);
  }

  // Fallback to structured agent resolution (handles states, islands, regions, or spelling variants)
  try {
    const agentResolved = await resolvePlaceFallbackWithAgent({ city, state, country, query });
    if (agentResolved) {
      geocodeCache.set(cacheKey, agentResolved);
      return agentResolved;
    }
  } catch (err) {
    console.warn('Agent geocoder fallback failed:', err instanceof Error ? err.message : err);
  }

  return null;
}

async function fetchLiveWeatherForPlace(dest: ActiveDestination): Promise<LiveWeatherInfo> {
  const fallback: LiveWeatherInfo = {
    city: dest.city,
    state: dest.state,
    country: dest.country,
    temperatureC: 18,
    feelsLikeC: 18,
    windKmh: 10,
    condition: 'Live feed temporarily unreachable',
    isRainy: false,
    source: 'Open-Meteo (unavailable)',
    updatedAt: new Date().toISOString(),
  };

  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 4500);
    const url = `https://api.open-meteo.com/v1/forecast?latitude=${dest.lat}&longitude=${dest.lng}&current=temperature_2m,apparent_temperature,weather_code,wind_speed_10m`;
    const resp = await fetch(url, { signal: controller.signal });
    clearTimeout(timer);
    if (!resp.ok) return fallback;
    const data = (await resp.json()) as {
      current?: {
        temperature_2m: number;
        apparent_temperature: number;
        weather_code: number;
        wind_speed_10m: number;
      };
    };
    if (!data.current) return fallback;
    const desc = describeWmoCode(data.current.weather_code);
    return {
      city: dest.city,
      state: dest.state,
      country: dest.country,
      temperatureC: Math.round(data.current.temperature_2m),
      feelsLikeC: Math.round(data.current.apparent_temperature),
      windKmh: Math.round(data.current.wind_speed_10m),
      condition: desc.label,
      isRainy: desc.isRainy,
      source: 'Open-Meteo Live Meteorological API',
      updatedAt: new Date().toISOString(),
    };
  } catch {
    return fallback;
  }
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '1mb' }));

  const api = express.Router();
  api.use(resolveUser);

  // --- AUTHENTICATION ---
  api.post('/auth/register', rateLimiter(20), (req: Request, res: Response) => {
    const { name, email, password, homeCity } = req.body as {
      name?: string;
      email?: string;
      password?: string;
      homeCity?: string;
    };
    if (!name?.trim() || !email?.trim() || !password || password.length < 8) {
      res.status(400).json({ error: 'Name, valid email, and password (min 8 chars) are required.' });
      return;
    }
    const normalizedEmail = email.trim().toLowerCase();
    const state = travelStore.getState();
    if (state.users.some((u) => u.email === normalizedEmail)) {
      res.status(409).json({ error: 'An account with this email already exists.' });
      return;
    }
    const salt = crypto.randomBytes(16).toString('hex');
    const hash = crypto.scryptSync(password, salt, 64).toString('hex');
    const user = {
      id: `usr-${crypto.randomUUID().slice(0, 8)}`,
      name: name.trim().slice(0, 80),
      email: normalizedEmail,
      homeCity: (homeCity || '').trim().slice(0, 80),
      passwordSalt: salt,
      passwordHash: hash,
      createdAt: new Date().toISOString(),
    };
    state.users.push(user);
    state.preferencesByUser[user.id] = { ...DEFAULT_PREFERENCES };
    state.activeDestinationByUser[user.id] = null;
    travelStore.logAudit(user.id, 'USER_REGISTERED', 'LOW', `Registered traveler account ${user.email}.`);
    const token = signToken(user.id, user.email);
    res.status(201).json({
      token,
      user: {
        id: user.id,
        name: user.name,
        email: user.email,
        homeCity: user.homeCity,
        createdAt: user.createdAt,
      },
    });
  });

  api.post('/auth/login', rateLimiter(30), (req: Request, res: Response) => {
    const { email, password } = req.body as { email?: string; password?: string };
    if (!email?.trim() || !password) {
      res.status(400).json({ error: 'Email and password are required.' });
      return;
    }
    const normalizedEmail = email.trim().toLowerCase();
    const user = travelStore.getState().users.find((u) => u.email === normalizedEmail);
    if (!user) {
      res.status(401).json({ error: 'Invalid email or password.' });
      return;
    }
    const candidate = crypto.scryptSync(password, user.passwordSalt, 64);
    const stored = Buffer.from(user.passwordHash, 'hex');
    if (candidate.length !== stored.length || !crypto.timingSafeEqual(candidate, stored)) {
      res.status(401).json({ error: 'Invalid email or password.' });
      return;
    }
    const token = signToken(user.id, user.email);
    travelStore.logAudit(user.id, 'USER_SIGNED_IN', 'LOW', `Signed in as ${user.email}.`);
    res.json({
      token,
      user: {
        id: user.id,
        name: user.name,
        email: user.email,
        homeCity: user.homeCity,
        createdAt: user.createdAt,
      },
    });
  });

  api.post('/auth/logout', (req: AuthedRequest, res: Response) => {
    if (req.authToken) {
      revokedTokens.add(req.authToken);
    }
    res.json({ ok: true });
  });

  // --- DESTINATION RESOLUTION & USER PREFERENCES ---
  api.get('/places/resolve', rateLimiter(40), async (req: Request, res: Response) => {
    const { city, state, country, q } = req.query as Record<string, string | undefined>;
    if (!city?.trim() && !state?.trim() && !country?.trim() && !q?.trim()) {
      res.status(400).json({ error: 'Provide a country, state/region, or city to look up.' });
      return;
    }
    const resolved = await resolvePlaceWorldwide({ city, state, country, query: q });
    if (!resolved) {
      res.status(404).json({ error: 'Could not locate that place. Please check the spelling or add the country.' });
      return;
    }
    res.json({ destination: resolved });
  });

  api.get('/users/me', (req: AuthedRequest, res: Response) => {
    const userId = req.userId!;
    const state = travelStore.getState();
    const user = state.users.find((u) => u.id === userId) || state.users[0];
    const preferences = state.preferencesByUser[user.id] || DEFAULT_PREFERENCES;
    const activeDestination = travelStore.getActiveDestination(user.id);
    res.json({
      user: {
        id: user.id,
        name: user.name,
        email: user.email,
        homeCity: user.homeCity,
        createdAt: user.createdAt,
      },
      preferences,
      activeDestination,
    });
  });

  api.put('/users/destination', rateLimiter(30), async (req: AuthedRequest, res: Response) => {
    const userId = req.userId!;
    const body = req.body as {
      clear?: boolean;
      country?: string;
      state?: string;
      city?: string;
      query?: string;
      lat?: number;
      lng?: number;
      currency?: string;
      displayName?: string;
    };

    if (body.clear) {
      travelStore.setActiveDestination(userId, null);
      travelStore.logAudit(userId, 'DESTINATION_CLEARED', 'LOW', 'Cleared active travel destination.');
      res.json({ activeDestination: null });
      return;
    }

    if (!body.city?.trim() && !body.state?.trim() && !body.country?.trim() && !body.query?.trim()) {
      res.status(400).json({ error: 'Please enter a country, state/region, or city.' });
      return;
    }

    let destination: ActiveDestination | null = null;
    if (
      typeof body.lat === 'number' &&
      typeof body.lng === 'number' &&
      body.city?.trim() &&
      body.country?.trim()
    ) {
      const displayParts = [body.city.trim(), body.state?.trim(), body.country.trim()].filter(
        (p, idx, arr) => Boolean(p) && arr.indexOf(p) === idx
      );
      destination = {
        city: body.city.trim(),
        state: body.state?.trim() || undefined,
        country: body.country.trim(),
        lat: body.lat,
        lng: body.lng,
        currency: (body.currency || inferCurrencyFromCountry(undefined, body.country)).toUpperCase(),
        displayName: body.displayName?.trim() || displayParts.join(', '),
      };
    } else {
      destination = await resolvePlaceWorldwide({
        city: body.city,
        state: body.state,
        country: body.country,
        query: body.query,
      });
    }

    if (!destination) {
      res.status(404).json({
        error: 'We could not find coordinates for that place. Try specifying both the city and country.',
      });
      return;
    }

    travelStore.setActiveDestination(userId, destination);
    travelStore.logAudit(
      userId,
      'DESTINATION_SELECTED',
      'LOW',
      `User set destination to ${destination.displayName} (${destination.currency}).`
    );
    res.json({ activeDestination: destination });
  });

  api.patch('/users/preferences', (req: AuthedRequest, res: Response) => {
    const userId = req.userId!;
    const state = travelStore.getState();
    const current = state.preferencesByUser[userId] || { ...DEFAULT_PREFERENCES };
    const updated = { ...current, ...(req.body as Partial<typeof DEFAULT_PREFERENCES>) };
    state.preferencesByUser[userId] = updated;
    travelStore.logAudit(userId, 'PREFERENCES_UPDATED', 'MEDIUM', 'Updated privacy-controlled travel preferences.');
    res.json({ preferences: updated });
  });

  api.delete('/users/history', (req: AuthedRequest, res: Response) => {
    const userId = req.userId!;
    const state = travelStore.getState();
    state.savedPlaces = state.savedPlaces.filter((p) => p.userId !== userId);
    state.actions = state.actions.filter((a) => a.userId !== userId);
    travelStore.logAudit(userId, 'TRAVEL_HISTORY_CLEARED', 'MEDIUM', 'User cleared saved travel history and action logs.');
    res.json({ ok: true });
  });

  // --- MULTI-AGENT AI ORCHESTRATION ---
  api.post('/ai/orchestrate', rateLimiter(25), async (req: AuthedRequest, res: Response) => {
    const userId = req.userId!;
    const { prompt, activeDestination: clientDest, history } = req.body as {
      prompt?: string;
      activeDestination?: ActiveDestination | null;
      history?: Array<{ role: 'user' | 'assistant'; content: string }>;
    };
    if (!prompt || !prompt.trim()) {
      res.status(400).json({ error: 'Prompt is required.' });
      return;
    }
    try {
      const preferences = travelStore.getState().preferencesByUser[userId] || DEFAULT_PREFERENCES;
      const activeDestination = clientDest ?? travelStore.getActiveDestination(userId);
      const result = await orchestrateMultiAgentTask({
        userId,
        prompt: prompt.trim(),
        preferences,
        activeDestination,
        history: Array.isArray(history) ? history : [],
      });
      res.json(result);
    } catch (err) {
      console.error('Multi-agent orchestration failed:', err);
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Multi-agent orchestration error.',
      });
    }
  });

  api.get('/ai/actions', (req: AuthedRequest, res: Response) => {
    const userId = req.userId!;
    const state = travelStore.getState();
    const actions = state.actions.filter((a) => a.userId === userId);
    const auditLogs = state.auditLogs.filter((l) => l.userId === userId).slice(0, 30);
    res.json({ actions, auditLogs });
  });

  api.post('/ai/actions/:id/approve', (req: AuthedRequest, res: Response) => {
    const userId = req.userId!;
    const { approvalToken } = req.body as { approvalToken?: string };
    const state = travelStore.getState();
    const action = state.actions.find((a) => a.id === req.params.id && a.userId === userId);
    if (!action) {
      res.status(404).json({ error: 'Pending action not found.' });
      return;
    }
    if (action.status !== 'PENDING_APPROVAL') {
      res.status(409).json({ error: `Action is already ${action.status}.`, action });
      return;
    }
    if (Date.now() > new Date(action.expiresAt).getTime()) {
      action.status = 'EXPIRED';
      travelStore.persist();
      res.status(410).json({ error: 'Approval token expired. Request the action again.' });
      return;
    }
    if (!approvalToken || approvalToken !== action.approvalToken) {
      res.status(403).json({ error: 'Invalid approval token.' });
      return;
    }

    let createdBooking = null;
    if (action.actionType === 'BOOK_HOTEL') {
      const existing = state.bookings.find((b) => b.approvalId === action.id);
      if (!existing) {
        const p = action.payload as {
          hotelId: string;
          hotelName: string;
          city: string;
          state?: string;
          country: string;
          roomType: string;
          nights: number;
          guests: number;
          currency: string;
          totalPaid: number;
          provider: string;
          checkIn?: string;
          checkOut?: string;
        };
        const defaultCheckIn = new Date(Date.now() + 14 * 86400_000).toISOString().slice(0, 10);
        const checkIn = p.checkIn || defaultCheckIn;
        const checkOutDate = new Date(checkIn);
        checkOutDate.setDate(checkOutDate.getDate() + (p.nights || 3));
        const booking = {
          id: `bkg-${crypto.randomUUID().slice(0, 8)}`,
          userId,
          confirmationCode: `WFR-${crypto.randomBytes(3).toString('hex').toUpperCase()}`,
          hotelId: p.hotelId,
          hotelName: p.hotelName,
          city: p.city,
          state: p.state,
          country: p.country,
          roomType: p.roomType,
          checkIn,
          checkOut: p.checkOut || checkOutDate.toISOString().slice(0, 10),
          nights: p.nights || 3,
          guests: p.guests || 1,
          currency: p.currency,
          totalPaid: p.totalPaid,
          provider: p.provider,
          status: 'CONFIRMED' as const,
          approvalId: action.id,
          createdAt: new Date().toISOString(),
        };
        state.bookings.unshift(booking);
        createdBooking = booking;
        action.resultMessage = `Sandbox reservation confirmed (${booking.confirmationCode}) via ${booking.provider}.`;
      } else {
        createdBooking = existing;
        action.resultMessage = `Idempotent replay: reservation ${existing.confirmationCode} already confirmed.`;
      }
    } else if (action.actionType === 'CANCEL_BOOKING') {
      const bookingId = String(action.payload.bookingId || '');
      const b = state.bookings.find((item) => item.id === bookingId && item.userId === userId);
      if (b) {
        b.status = 'CANCELLED';
        b.cancelledAt = new Date().toISOString();
        action.resultMessage = `Reservation ${b.confirmationCode} cancelled and reconciled.`;
      }
    } else if (action.actionType === 'SHARE_LOCATION') {
      const dest = travelStore.getActiveDestination(userId);
      const session = {
        id: `loc-${crypto.randomUUID().slice(0, 8)}`,
        userId,
        contactIds: state.emergencyContacts
          .filter((c) => c.userId === userId && c.trustedForLocation)
          .map((c) => c.id),
        lat: Number(action.payload.lat) || dest?.lat || 0,
        lng: Number(action.payload.lng) || dest?.lng || 0,
        label: String(action.payload.label || dest?.displayName || 'Shared Coordinates'),
        expiresAt: new Date(Date.now() + 60 * 60 * 1000).toISOString(),
        active: true,
        createdAt: new Date().toISOString(),
      };
      state.locationShares.unshift(session);
      action.resultMessage = `Location-sharing link active for 60 minutes with ${session.contactIds.length} trusted contact(s).`;
    } else {
      action.resultMessage = 'Approved action executed and recorded.';
    }

    action.status = 'APPROVED_EXECUTED';
    action.executedAt = new Date().toISOString();
    travelStore.logAudit(
      userId,
      `ACTION_APPROVED_${action.actionType}`,
      action.riskLevel,
      `${action.title}: ${action.resultMessage}`
    );

    res.json({ action, booking: createdBooking });
  });

  api.post('/ai/actions/:id/reject', (req: AuthedRequest, res: Response) => {
    const userId = req.userId!;
    const state = travelStore.getState();
    const action = state.actions.find((a) => a.id === req.params.id && a.userId === userId);
    if (!action) {
      res.status(404).json({ error: 'Pending action not found.' });
      return;
    }
    action.status = 'REJECTED';
    action.resultMessage = 'Rejected by user before execution.';
    travelStore.logAudit(userId, `ACTION_REJECTED_${action.actionType}`, action.riskLevel, `User declined: ${action.title}`);
    res.json({ action });
  });

  // --- DYNAMIC WORLDWIDE HOTELS & APPROVAL-GATED BOOKINGS ---
  api.get('/hotels/search', rateLimiter(25), async (req: AuthedRequest, res: Response) => {
    const {
      city,
      state,
      country,
      type,
      nights,
      maxBudget,
      minRating,
      facility,
      sortBy,
      refresh,
    } = req.query as Record<string, string | undefined>;

    const hasPlaceQuery = Boolean(city?.trim() || state?.trim() || country?.trim());
    if (!hasPlaceQuery) {
      res.json({
        hotels: [],
        needsDestination: true,
        sortedBy: sortBy || 'total_asc',
        retrievedAt: new Date().toISOString(),
      });
      return;
    }

    const searchParams = {
      city: city?.trim(),
      state: state?.trim(),
      country: country?.trim(),
      type,
      nights: nights ? Number(nights) : 3,
      maxBudget: maxBudget ? Number(maxBudget) : undefined,
      minRating: minRating ? Number(minRating) : undefined,
      facility,
      sortBy: (sortBy as 'total_asc' | 'total_desc' | 'rating_desc') || 'total_asc',
    };

    try {
      // Check if we already have cached offers for this user-requested place (ignoring narrow type/rating filters)
      const existingForPlace = travelStore.searchHotels({
        city: searchParams.city,
        state: searchParams.state,
        country: searchParams.country,
        nights: searchParams.nights,
      });

      let resolvedPlace: ActiveDestination | null = null;
      if (existingForPlace.length === 0 || refresh === 'true') {
        resolvedPlace = await resolvePlaceWorldwide({
          city: searchParams.city,
          state: searchParams.state,
          country: searchParams.country,
        });

        const targetCity = resolvedPlace?.city || searchParams.city || searchParams.state || searchParams.country || '';
        const targetState = resolvedPlace?.state || searchParams.state;
        const targetCountry = resolvedPlace?.country || searchParams.country || targetCity;
        const targetCurrency = resolvedPlace?.currency || inferCurrencyFromCountry(undefined, targetCountry);

        const generated = await searchDynamicHotelsWithAgent({
          city: targetCity,
          state: targetState,
          country: targetCountry,
          lat: resolvedPlace?.lat ?? 0,
          lng: resolvedPlace?.lng ?? 0,
          currency: targetCurrency,
          preferredType: type,
        });

        travelStore.saveDynamicHotels(generated);
      }

      const hotels = travelStore.searchHotels({
        ...searchParams,
        city: resolvedPlace?.city || searchParams.city,
        country: resolvedPlace?.country || searchParams.country,
      });

      res.json({
        hotels,
        resolvedPlace,
        needsDestination: false,
        sortedBy: searchParams.sortBy,
        retrievedAt: new Date().toISOString(),
      });
    } catch (err) {
      console.error('Dynamic hotel search failed:', err);
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Unable to search stays for this destination right now.',
      });
    }
  });

  api.post('/hotels/bookings/request', (req: AuthedRequest, res: Response) => {
    const userId = req.userId!;
    const { hotelId, nights, guests, checkIn } = req.body as {
      hotelId?: string;
      nights?: number;
      guests?: number;
      checkIn?: string;
    };
    if (!hotelId) {
      res.status(400).json({ error: 'hotelId is required.' });
      return;
    }
    const hotel = travelStore.findHotelOfferById(hotelId, nights || 3);
    if (!hotel) {
      res.status(404).json({ error: 'Selected accommodation offer not found. Please refresh search.' });
      return;
    }
    const now = Date.now();
    const defaultCheckIn = new Date(Date.now() + 14 * 86400_000).toISOString().slice(0, 10);
    const action: PendingAction = {
      id: `act-${crypto.randomUUID().slice(0, 8)}`,
      approvalToken: crypto.randomBytes(12).toString('hex'),
      idempotencyKey: `idem-book-${hotel.id}-${checkIn || defaultCheckIn}-${nights || 3}`,
      actionType: 'BOOK_HOTEL',
      riskLevel: 'HIGH',
      title: `Confirm Booking: ${hotel.name}`,
      summary: `${hotel.roomType} · ${hotel.nights} nights · ${guests || 1} guest(s) · Total payable ${hotel.currency} ${hotel.totalPayablePrice.toLocaleString()} (includes ${hotel.currency} ${hotel.taxes} tax + ${hotel.currency} ${hotel.additionalFees} fees). ${hotel.cancellationTerms}.`,
      agentId: 'hotel',
      payload: {
        hotelId: hotel.id,
        hotelName: hotel.name,
        city: hotel.city,
        state: hotel.state,
        country: hotel.country,
        roomType: hotel.roomType,
        nights: hotel.nights,
        guests: guests || 1,
        checkIn: checkIn || defaultCheckIn,
        currency: hotel.currency,
        totalPaid: hotel.totalPayablePrice,
        provider: hotel.provider,
      },
      status: 'PENDING_APPROVAL',
      createdAt: new Date(now).toISOString(),
      expiresAt: new Date(now + 15 * 60 * 1000).toISOString(),
    };
    travelStore.getState().actions.unshift({ ...action, userId });
    travelStore.logAudit(
      userId,
      'BOOKING_APPROVAL_REQUESTED',
      'HIGH',
      `Requested high-risk approval to book ${hotel.name} in ${hotel.city}, ${hotel.country} for ${hotel.currency} ${hotel.totalPayablePrice}.`
    );
    res.status(201).json({ action });
  });

  api.get('/hotels/bookings', (req: AuthedRequest, res: Response) => {
    const userId = req.userId!;
    const bookings = travelStore.getState().bookings.filter((b) => b.userId === userId);
    res.json({ bookings });
  });

  api.post('/hotels/bookings/:id/cancel-request', (req: AuthedRequest, res: Response) => {
    const userId = req.userId!;
    const booking = travelStore
      .getState()
      .bookings.find((b) => b.id === req.params.id && b.userId === userId);
    if (!booking) {
      res.status(404).json({ error: 'Booking not found.' });
      return;
    }
    const now = Date.now();
    const action: PendingAction = {
      id: `act-${crypto.randomUUID().slice(0, 8)}`,
      approvalToken: crypto.randomBytes(12).toString('hex'),
      idempotencyKey: `idem-cancel-${booking.id}`,
      actionType: 'CANCEL_BOOKING',
      riskLevel: 'HIGH',
      title: `Cancel Reservation ${booking.confirmationCode}`,
      summary: `Cancel ${booking.hotelName} (${booking.checkIn} to ${booking.checkOut}) via ${booking.provider}.`,
      agentId: 'hotel',
      payload: { bookingId: booking.id },
      status: 'PENDING_APPROVAL',
      createdAt: new Date(now).toISOString(),
      expiresAt: new Date(now + 10 * 60 * 1000).toISOString(),
    };
    travelStore.getState().actions.unshift({ ...action, userId });
    travelStore.persist();
    res.status(201).json({ action });
  });

  // --- NEIGHBOURHOOD INTELLIGENCE & ROUTE ADVISOR ---
  api.post('/areas/report', rateLimiter(15), async (req: Request, res: Response) => {
    const { neighbourhood, city, state, country, question } = req.body as {
      neighbourhood?: string;
      city?: string;
      state?: string;
      country?: string;
      question?: string;
    };
    if (!city?.trim() && !country?.trim()) {
      res.status(400).json({ error: 'Please enter a city or country for local area notes.' });
      return;
    }
    try {
      const report = await generateNeighbourhoodReport({
        neighbourhood: neighbourhood?.trim() || 'Central District',
        city: city?.trim() || state?.trim() || country?.trim() || '',
        state: state?.trim() || undefined,
        country: country?.trim() || '',
        question,
      });
      res.json({ report });
    } catch (err) {
      console.error('Area report failed:', err);
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Failed to generate area intelligence report.',
      });
    }
  });

  api.post('/navigation/advise', rateLimiter(20), async (req: Request, res: Response) => {
    const { origin, destination, question, routeSummary } = req.body as {
      origin?: string;
      destination?: string;
      question?: string;
      routeSummary?: string;
    };
    if (!question?.trim()) {
      res.status(400).json({ error: 'Navigation question is required.' });
      return;
    }
    try {
      const result = await adviseRouteWithAgent({
        origin: origin || 'Current Location',
        destination: destination || 'Destination',
        question: question.trim(),
        routeSummary,
      });
      res.json(result);
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Navigation advisor unavailable.',
      });
    }
  });

  // --- TRANSLATION ---
  api.post('/translation/text', rateLimiter(40), async (req: Request, res: Response) => {
    const { text, sourceLanguage, targetLanguage } = req.body as {
      text?: string;
      sourceLanguage?: string;
      targetLanguage?: string;
    };
    if (!text?.trim() || !targetLanguage?.trim()) {
      res.status(400).json({ error: 'Text and target language are required.' });
      return;
    }
    try {
      const result = await translateWithAgent({
        text: text.trim(),
        sourceLanguage: sourceLanguage || 'Auto-detect',
        targetLanguage: targetLanguage.trim(),
      });
      res.json(result);
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Translation service error.',
      });
    }
  });

  // --- TRIPS & DYNAMIC ITINERARY ---
  api.get('/trips', (req: AuthedRequest, res: Response) => {
    const userId = req.userId!;
    const state = travelStore.getState();
    res.json({
      trips: state.trips.filter((t) => t.userId === userId),
      savedPlaces: state.savedPlaces.filter((p) => p.userId === userId),
    });
  });

  api.post('/trips/generate', rateLimiter(15), async (req: AuthedRequest, res: Response) => {
    const userId = req.userId!;
    const {
      origin,
      destination,
      state: regionState,
      country,
      daysCount,
      budget,
      currency,
      travellers,
      pace,
      interests,
      foodPreferences,
      accessibility,
      startDate,
      weatherCondition,
    } = req.body as {
      origin?: string;
      destination?: string;
      state?: string;
      country?: string;
      daysCount?: number;
      budget?: number;
      currency?: string;
      travellers?: number;
      pace?: 'Relaxed' | 'Balanced' | 'Fast';
      interests?: string[];
      foodPreferences?: string;
      accessibility?: string;
      startDate?: string;
      weatherCondition?: string;
    };

    if (!destination?.trim() && !country?.trim()) {
      res.status(400).json({ error: 'Please specify where you want to travel.' });
      return;
    }

    const destCity = destination?.trim() || regionState?.trim() || country?.trim() || '';
    const destCountry = country?.trim() || destCity;
    const resolvedCurrency = (currency || inferCurrencyFromCountry(undefined, destCountry) || 'USD').toUpperCase();

    try {
      const generated = await generateStructuredItinerary({
        origin: origin?.trim() || 'Flexible departure',
        destination: destCity,
        state: regionState?.trim() || undefined,
        country: destCountry,
        daysCount: daysCount || 3,
        budget: Number(budget) || 1000,
        currency: resolvedCurrency,
        travellers: Number(travellers) || 1,
        pace: pace || 'Balanced',
        interests: Array.isArray(interests) ? interests : ['Culture', 'Local Food'],
        foodPreferences: foodPreferences || 'Local cuisine',
        accessibility: accessibility || 'Standard',
        weatherCondition,
      });

      const start = startDate || new Date(Date.now() + 14 * 86400_000).toISOString().slice(0, 10);
      const endObj = new Date(start);
      endObj.setDate(endObj.getDate() + Math.max(1, (daysCount || 3) - 1));

      const newTrip = {
        id: `trip-${crypto.randomUUID().slice(0, 8)}`,
        userId,
        title: generated.title || `${destCity} Itinerary`,
        origin: origin?.trim() || 'Flexible departure',
        destination: destCity,
        state: regionState?.trim() || undefined,
        country: destCountry,
        startDate: start,
        endDate: endObj.toISOString().slice(0, 10),
        status: 'UPCOMING' as const,
        budgetTotal: Number(budget) || 1000,
        currency: resolvedCurrency,
        travellers: Number(travellers) || 1,
        pace: pace || 'Balanced',
        interests: Array.isArray(interests) ? interests : ['Culture', 'Local Food'],
        hotelSummary: generated.hotelSuggestion,
        days: generated.days || [],
        version: 1,
        updatedAt: new Date().toISOString(),
      };

      travelStore.getState().trips.unshift(newTrip);
      travelStore.logAudit(
        userId,
        'ITINERARY_GENERATED',
        'LOW',
        `Generated ${newTrip.days.length}-day itinerary for ${newTrip.destination}, ${newTrip.country}.`
      );
      res.status(201).json({ trip: newTrip });
    } catch (err) {
      console.error('Itinerary generation error:', err);
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Could not generate itinerary.',
      });
    }
  });

  api.post('/trips/:id/adapt', rateLimiter(15), async (req: AuthedRequest, res: Response) => {
    const userId = req.userId!;
    const { reason } = req.body as { reason?: string };
    const trip = travelStore
      .getState()
      .trips.find((t) => t.id === req.params.id && t.userId === userId);
    if (!trip) {
      res.status(404).json({ error: 'Trip not found.' });
      return;
    }
    try {
      const adapted = await generateStructuredItinerary({
        origin: trip.origin,
        destination: trip.destination,
        state: trip.state,
        country: trip.country,
        daysCount: Math.max(1, trip.days.length),
        budget: trip.budgetTotal,
        currency: trip.currency,
        travellers: trip.travellers,
        pace: trip.pace,
        interests: trip.interests,
        foodPreferences: 'Local cuisine',
        accessibility: 'Standard',
        weatherCondition: reason || 'Heavy rain forecast — prioritize covered/indoor attractions and short transit transfers',
      });
      res.json({
        proposal: {
          tripId: trip.id,
          reason: reason || 'Dynamic weather/disruption adaptation',
          days: adapted.days,
        },
      });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Adaptation failed.',
      });
    }
  });

  api.patch('/trips/:id', (req: AuthedRequest, res: Response) => {
    const userId = req.userId!;
    const trip = travelStore
      .getState()
      .trips.find((t) => t.id === req.params.id && t.userId === userId);
    if (!trip) {
      res.status(404).json({ error: 'Trip not found.' });
      return;
    }
    const { days, budgetTotal } = req.body as { days?: typeof trip.days; budgetTotal?: number };
    if (Array.isArray(days)) trip.days = days;
    if (typeof budgetTotal === 'number' && budgetTotal > 0) trip.budgetTotal = budgetTotal;
    trip.version += 1;
    trip.updatedAt = new Date().toISOString();
    travelStore.logAudit(userId, 'ITINERARY_MODIFIED', 'MEDIUM', `Updated itinerary "${trip.title}" to v${trip.version}.`);
    res.json({ trip });
  });

  api.post('/saved-places', (req: AuthedRequest, res: Response) => {
    const userId = req.userId!;
    const { name, city, state, country, category, notes } = req.body as Record<string, string>;
    if (!name?.trim()) {
      res.status(400).json({ error: 'Place name is required.' });
      return;
    }
    const item = {
      id: `sp-${crypto.randomUUID().slice(0, 8)}`,
      userId,
      name: name.trim(),
      city: (city || '').trim(),
      state: (state || '').trim() || undefined,
      country: (country || '').trim(),
      category: (category || 'Attraction').trim(),
      notes: (notes || '').trim(),
      savedAt: new Date().toISOString(),
    };
    travelStore.getState().savedPlaces.unshift(item);
    travelStore.persist();
    res.status(201).json({ place: item });
  });

  // --- EXPENSES & EXCHANGE RATES ---
  api.get('/expenses', (req: AuthedRequest, res: Response) => {
    const userId = req.userId!;
    const expenses = travelStore.getState().expenses.filter((e) => e.userId === userId);
    res.json({ expenses, exchangeRates: EXCHANGE_RATES_FROM_USD });
  });

  api.post('/expenses', (req: AuthedRequest, res: Response) => {
    const userId = req.userId!;
    const { tripId, title, category, amount, currency, isEstimated, date, notes } = req.body as {
      tripId?: string;
      title?: string;
      category?: ExpenseCategory;
      amount?: number;
      currency?: string;
      isEstimated?: boolean;
      date?: string;
      notes?: string;
    };
    if (!title?.trim() || typeof amount !== 'number' || amount <= 0) {
      res.status(400).json({ error: 'Valid expense title and positive amount are required.' });
      return;
    }
    const dest = travelStore.getActiveDestination(userId);
    const cur = (currency || dest?.currency || 'USD').toUpperCase();
    const item = {
      id: `exp-${crypto.randomUUID().slice(0, 8)}`,
      userId,
      tripId: tripId || 'general',
      title: title.trim().slice(0, 120),
      category: category || 'Other',
      amount: Number(amount.toFixed(2)),
      currency: cur,
      usdAmount: convertCurrency(amount, cur, 'USD'),
      isEstimated: Boolean(isEstimated),
      date: date || new Date().toISOString().slice(0, 10),
      notes: notes?.trim().slice(0, 240),
      synced: true,
    };
    travelStore.getState().expenses.unshift(item);
    travelStore.persist();
    res.status(201).json({ expense: item });
  });

  api.delete('/expenses/:id', (req: AuthedRequest, res: Response) => {
    const userId = req.userId!;
    const state = travelStore.getState();
    state.expenses = state.expenses.filter((e) => !(e.id === req.params.id && e.userId === userId));
    travelStore.persist();
    res.json({ ok: true });
  });

  api.post('/expenses/optimize', rateLimiter(15), async (req: AuthedRequest, res: Response) => {
    const userId = req.userId!;
    const { tripId } = req.body as { tripId?: string };
    const state = travelStore.getState();
    const trip = state.trips.find((t) => t.id === tripId && t.userId === userId);
    const dest = travelStore.getActiveDestination(userId);
    const items = state.expenses.filter((e) => e.userId === userId && (!trip || e.tripId === trip.id));
    const summary = items
      .map((i) => `${i.category}: ${i.currency} ${i.amount} (${i.isEstimated ? 'Estimated' : 'Actual'}) - ${i.title}`)
      .join('\n');
    try {
      const result = await optimizeBudgetWithAgent({
        tripTitle: trip?.title || (dest ? `${dest.displayName} Trip` : 'Travel Budget'),
        currency: trip?.currency || dest?.currency || 'USD',
        budgetTotal: trip?.budgetTotal || 1000,
        expensesSummary: summary || 'No expenses logged yet.',
      });
      res.json(result);
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Budget advisor unavailable.' });
    }
  });

  // --- REAL-TIME WEATHER & TRAVEL INTELLIGENCE ---
  api.get('/intelligence/live', async (req: AuthedRequest, res: Response) => {
    const userId = req.userId!;
    const { city, state, country, lat, lng } = req.query as Record<string, string | undefined>;

    let dest: ActiveDestination | null = null;
    if (lat && lng && Number.isFinite(Number(lat)) && Number.isFinite(Number(lng)) && city) {
      dest = {
        city,
        state: state || undefined,
        country: country || city,
        lat: Number(lat),
        lng: Number(lng),
        currency: inferCurrencyFromCountry(undefined, country),
        displayName: [city, state, country].filter(Boolean).join(', '),
      };
    } else if (city || state || country) {
      dest = await resolvePlaceWorldwide({ city, state, country });
    } else {
      dest = travelStore.getActiveDestination(userId);
    }

    if (!dest) {
      res.json({
        weather: null,
        alerts: [],
        exchangeRates: EXCHANGE_RATES_FROM_USD,
        needsDestination: true,
      });
      return;
    }

    const weather = await fetchLiveWeatherForPlace(dest);
    const alerts: TravelAlert[] = [];

    if (weather.isRainy) {
      alerts.push({
        id: 'alrt-wx-rain',
        severity: 'warning',
        category: 'Weather',
        title: `Precipitation detected in ${weather.city}`,
        description: `Current reading is ${weather.condition} (${weather.temperatureC}°C, wind ${weather.windKmh} km/h). Consider shifting outdoor stops to covered venues.`,
        suggestedAction: 'Adapt Itinerary for Rain',
        source: weather.source,
        updatedAt: weather.updatedAt,
      });
    } else {
      alerts.push({
        id: 'alrt-wx-clear',
        severity: 'info',
        category: 'Weather',
        title: `Current conditions in ${weather.city}`,
        description: `${weather.condition} at ${weather.temperatureC}°C (feels like ${weather.feelsLikeC}°C, wind ${weather.windKmh} km/h).`,
        source: weather.source,
        updatedAt: weather.updatedAt,
      });
    }

    const localRate = EXCHANGE_RATES_FROM_USD[dest.currency];
    if (localRate && dest.currency !== 'USD') {
      alerts.push({
        id: 'alrt-fx-local',
        severity: 'info',
        category: 'Currency',
        title: `Reference FX for ${dest.country} (${dest.currency})`,
        description: `1 USD ≈ ${localRate} ${dest.currency}. Always confirm card settlement rates before checkout.`,
        source: 'Currency Reference Desk',
        updatedAt: new Date().toISOString(),
      });
    }

    res.json({
      weather,
      alerts,
      exchangeRates: EXCHANGE_RATES_FROM_USD,
      needsDestination: false,
    });
  });

  // --- WORLDWIDE COUNTRY EMERGENCY DIRECTORY ---
  api.get('/emergency/country', rateLimiter(30), async (req: Request, res: Response) => {
    const country = String(req.query.country || '').trim();
    const state = String(req.query.state || '').trim();
    if (!country) {
      res.status(400).json({ error: 'Please enter a country to look up emergency numbers.' });
      return;
    }

    // 1. Check built-in offline directory (case-insensitive match)
    const offlineMatch = EMERGENCY_DIRECTORY.find(
      (entry) => entry.country.toLowerCase() === country.toLowerCase()
    );
    const toCountryInfo = (entry: (typeof EMERGENCY_DIRECTORY)[number], st?: string): CountryEmergencyInfo => ({
      country: entry.country,
      state: st || undefined,
      police: entry.police,
      ambulance: entry.ambulance,
      fire: entry.fire,
      general: entry.generalEmergency,
      notes: `${entry.visitorGuidance} ${entry.transitConvention}`.trim(),
      localLanguage: entry.localLanguage,
      currency: entry.currency,
      source: 'Verified Offline Safety Directory',
    });
    if (offlineMatch && !state) {
      res.json({ info: toCountryInfo(offlineMatch) });
      return;
    }

    // 2. Check dynamic cache
    const cacheKey = `${country.toLowerCase()}|${state.toLowerCase()}`;
    const cached = travelStore.getState().emergencyCache[cacheKey];
    if (cached) {
      res.json({ info: cached });
      return;
    }

    // 3. Dynamically look up any country/state worldwide
    try {
      const info = await lookupEmergencyDirectoryWithAgent(country, state || undefined);
      travelStore.getState().emergencyCache[cacheKey] = info;
      travelStore.persist();
      res.json({ info });
    } catch (err) {
      if (offlineMatch) {
        res.json({ info: toCountryInfo(offlineMatch, state) });
        return;
      }
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Unable to look up emergency contacts for this country.',
      });
    }
  });

  // --- EMERGENCY CONTACTS & LOCATION SHARING ---
  api.get('/emergency/contacts', (req: AuthedRequest, res: Response) => {
    const userId = req.userId!;
    const state = travelStore.getState();
    res.json({
      contacts: state.emergencyContacts.filter((c) => c.userId === userId),
      activeShares: state.locationShares.filter(
        (s) => s.userId === userId && s.active && new Date(s.expiresAt).getTime() > Date.now()
      ),
    });
  });

  api.post('/emergency/contacts', (req: AuthedRequest, res: Response) => {
    const userId = req.userId!;
    const { name, relation, phone, trustedForLocation } = req.body as {
      name?: string;
      relation?: string;
      phone?: string;
      trustedForLocation?: boolean;
    };
    if (!name?.trim() || !phone?.trim()) {
      res.status(400).json({ error: 'Contact name and phone number are required.' });
      return;
    }
    const contact = {
      id: `ec-${crypto.randomUUID().slice(0, 8)}`,
      userId,
      name: name.trim().slice(0, 80),
      relation: (relation || 'Trusted Contact').trim().slice(0, 60),
      phone: phone.trim().slice(0, 40),
      trustedForLocation: Boolean(trustedForLocation),
    };
    travelStore.getState().emergencyContacts.push(contact);
    travelStore.persist();
    res.status(201).json({ contact });
  });

  api.delete('/emergency/contacts/:id', (req: AuthedRequest, res: Response) => {
    const userId = req.userId!;
    const state = travelStore.getState();
    state.emergencyContacts = state.emergencyContacts.filter(
      (c) => !(c.id === req.params.id && c.userId === userId)
    );
    travelStore.persist();
    res.json({ ok: true });
  });

  api.post('/emergency/share-request', (req: AuthedRequest, res: Response) => {
    const userId = req.userId!;
    const { lat, lng, label } = req.body as { lat?: number; lng?: number; label?: string };
    const dest = travelStore.getActiveDestination(userId);
    const safeLat = typeof lat === 'number' && Number.isFinite(lat) ? lat : dest?.lat;
    const safeLng = typeof lng === 'number' && Number.isFinite(lng) ? lng : dest?.lng;

    if (typeof safeLat !== 'number' || typeof safeLng !== 'number') {
      res.status(400).json({
        error: 'Set your destination or enable GPS first so we have real coordinates to share.',
      });
      return;
    }

    const safeLabel = label || dest?.displayName || 'Current Location';
    const now = Date.now();
    const action: PendingAction = {
      id: `act-${crypto.randomUUID().slice(0, 8)}`,
      approvalToken: crypto.randomBytes(12).toString('hex'),
      idempotencyKey: `idem-share-${Math.floor(now / 60000)}`,
      actionType: 'SHARE_LOCATION',
      riskLevel: 'HIGH',
      title: 'Approve Trusted Location Sharing',
      summary: `Share coordinates (${safeLat.toFixed(4)}, ${safeLng.toFixed(4)}) near ${safeLabel} with your trusted contacts for 60 minutes. Revocable anytime.`,
      agentId: 'safety',
      payload: { lat: safeLat, lng: safeLng, label: safeLabel },
      status: 'PENDING_APPROVAL',
      createdAt: new Date(now).toISOString(),
      expiresAt: new Date(now + 10 * 60 * 1000).toISOString(),
    };
    travelStore.getState().actions.unshift({ ...action, userId });
    travelStore.persist();
    res.status(201).json({ action });
  });

  api.post('/emergency/shares/:id/revoke', (req: AuthedRequest, res: Response) => {
    const userId = req.userId!;
    const share = travelStore
      .getState()
      .locationShares.find((s) => s.id === req.params.id && s.userId === userId);
    if (share) {
      share.active = false;
      travelStore.logAudit(userId, 'LOCATION_SHARE_REVOKED', 'HIGH', `Revoked location share ${share.id}.`);
    }
    res.json({ ok: true });
  });

  // --- OFFLINE SYNC ENGINE ---
  api.post('/sync/push', (req: AuthedRequest, res: Response) => {
    const userId = req.userId!;
    const { items } = req.body as { items?: SyncQueueItem[] };
    const appliedIds: string[] = [];
    const conflicts: Array<{ id: string; reason: string }> = [];
    const state = travelStore.getState();

    for (const item of items || []) {
      if (item.entity === 'expense' && item.operation === 'create') {
        const p = item.payload as {
          id?: string;
          tripId?: string;
          title?: string;
          category?: ExpenseCategory;
          amount?: number;
          currency?: string;
          isEstimated?: boolean;
          date?: string;
          notes?: string;
        };
        const dup = state.expenses.some((e) => e.id === p.id);
        if (!dup && p.title && p.amount) {
          const cur = (p.currency || 'USD').toUpperCase();
          state.expenses.unshift({
            id: p.id || `exp-${crypto.randomUUID().slice(0, 8)}`,
            userId,
            tripId: p.tripId || 'general',
            title: p.title,
            category: p.category || 'Other',
            amount: Number(p.amount),
            currency: cur,
            usdAmount: convertCurrency(Number(p.amount), cur, 'USD'),
            isEstimated: Boolean(p.isEstimated),
            date: p.date || new Date().toISOString().slice(0, 10),
            notes: p.notes,
            synced: true,
          });
        }
        appliedIds.push(item.id);
      } else if (item.entity === 'preference' && item.operation === 'update') {
        const current = state.preferencesByUser[userId] || { ...DEFAULT_PREFERENCES };
        state.preferencesByUser[userId] = { ...current, ...item.payload };
        appliedIds.push(item.id);
      } else {
        appliedIds.push(item.id);
      }
    }

    if (appliedIds.length > 0) {
      travelStore.logAudit(userId, 'OFFLINE_SYNC_PUSH', 'LOW', `Synchronized ${appliedIds.length} offline item(s).`);
    }

    res.json({
      appliedIds,
      conflicts,
      serverTimestamp: new Date().toISOString(),
    });
  });

  app.use('/api/v1', api);

  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('/{*splat}', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Wayfarer Travel Companion server running on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Server startup failed:', err);
  process.exit(1);
});
