// The nice views video: 8 places of NICE_VIEWS (src/mapWorld/map/niceViews.ts), each a few seconds of the airplane mode
// flying straight ahead from the view, as the airplane button does. Recorded by record.mjs:
//   npm run video -- --from niceViewShots                       all shots, joined into video/out/niceViews.mp4
//   npm run video -- --from niceViewShots --stills --shots paris   a few stills of a shot
import { video as flights } from './shots.mjs';

export const video = {
  ...flights,
  // the folder of the shots in video/out and the name of the joined video
  name: 'niceViews',
  // seconds flown from the view before the first frame, not recorded: the orbit pitch and height easing into the
  // flight, and the plane speeding up (1.5 s, see AirplaneController)
  cut: 1.5,
};

// A shot: its name (its file, for --shots), its length in seconds and the view, as copied from the URL. Its time of day
// is the one of the view, timeOfDay overrides it. params as in shots.mjs. The video plays them in this order.
export const shots = [
  { name: 'amsterdam', seconds: 4, view: 'lat=52.376002&lng=4.909186&dist=483&pitch=-22.36&yaw=81.57&time=sunset' },
  { name: 'singapore', seconds: 4, view: 'lat=1.285584&lng=103.859607&dist=915&pitch=-27.27&yaw=25.48&time=afternoon' },
  { name: 'seoul', seconds: 4, view: 'lat=37.589069&lng=126.974844&dist=961&pitch=-29.37&yaw=172.27&time=morning' },
  { name: 'hongkong', seconds: 4, view: 'lat=22.275807&lng=114.164348&dist=1406&pitch=-30.30&yaw=-11.80&time=sunrise' },
  { name: 'lofoten', seconds: 4, view: 'lat=68.240545&lng=14.542637&dist=961&pitch=-17.13&yaw=-66.78&time=afternoon' },
  { name: 'paris', seconds: 4, view: 'lat=48.859109&lng=2.293544&dist=1288&pitch=-35.20&yaw=-25.59&time=sunrise' },
  { name: 'kualalumpur', seconds: 4, view: 'lat=3.144224&lng=101.697996&dist=1406&pitch=-29.92&yaw=35.95&time=sunset' },
  { name: 'kowloon', seconds: 4, view: 'lat=22.330710&lng=114.150867&dist=1060&pitch=-35.63&yaw=17.14&time=afternoon' },
];
