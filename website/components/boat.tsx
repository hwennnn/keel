import { basePath } from '@/lib/shared';
import { tall, wide } from './boat-paths';

/** The five castings of the keel, from the stern forward, each a part of Keel and a page of the docs. */
export const parts = [
  {
    title: 'Spend caps',
    body: "A model call that does not fit the run's cap, or the cap of the tenant (the customer the run is for), is not sent.",
    prevents: 'A loop that ran all night.',
    href: '/docs/add-keel/spend',
  },
  {
    title: 'Writes that happen once',
    body: 'Before a tool that writes runs again, Keel asks your reconcile function whether the write is already there.',
    prevents: 'A retry that sent the email twice.',
    href: '/docs/add-keel/retries',
  },
  {
    title: 'Permissions in code',
    body: 'Each tool names the system it touches and whether it writes. An allow list per tenant decides.',
    prevents: 'A model that called a tool it should not have.',
    href: '/docs/add-keel/permissions',
  },
  {
    title: 'Approvals on the record',
    body: 'A person approves or denies, with a deadline. Who, when and why are stored.',
    prevents: 'An approval nobody recorded.',
    href: '/docs/add-keel/approval',
  },
  {
    title: 'A full record of every run',
    body: 'The step timeline, spend per call, approvals, refused calls and a report for each run.',
    prevents: 'A run nobody can explain afterwards.',
    href: '/docs/add-keel/record',
  },
];

export const boatLabel =
  "A drawing of a sailing boat cut off by the waterline. Above the water the boat, which is your agent, leans hard in a wind of retries, crashes and loops, with its tools as cargo on deck. Below the water its red hull carries a heavy keel cast in five numbered parts, which brings it upright: spend caps, writes that happen once, permissions, approvals and the record.";

type Art = typeof wide;

// The systems the email agent's tools touch, as in the run further down the page.
const cargo = ['search', 'mail', 'crm'];

/** The boat itself, back to front. */
export function Boat({ art, big }: { art: Art; big: boolean }) {
  return (
    <>
      <g className="b-sail">
        <path d={art.jib} />
        <path d={art.jibShade} className="b-shade" />
        <path d={art.jibSeams} className="b-seam" />
        <path d={art.main} />
        <path d={art.mainShade} className="b-shade" />
        <path d={art.mainSeams} className="b-seam" />
        {big ? <path d={art.reefs} className="b-seam" /> : null}
        <path d={art.boom} />
        <path d={art.gaff} />
        <path d={art.sprit} />
        <path d={art.mast} />
        <path d={art.rigging} className="b-line" />
        {art.crates.map((crate, i) => (
          <g key={crate.face}>
            <path d={crate.end} className="b-side" />
            <path d={crate.face} />
            {big ? <path d={crate.slats} className="b-seam" /> : null}
            {big ? (
              <text transform={`matrix(${crate.matrix.join(' ')}) scale(0.01)`} x={14} y={37} className="b-stencil">
                {cargo[i]}
              </text>
            ) : null}
          </g>
        ))}
      </g>
      <path d={art.pennant} className="b-pennant" />
      <path d={art.stockEdge} className="b-topsides" />
      <path d={art.stock} className="b-topsides" />
      <path d={art.rudderEdge} className="b-red-deep" />
      <path d={art.rudder} className="b-red" />
      <path d={art.topsides} className="b-topsides" />
      <path d={art.planks} className="b-plank" />
      <path d={art.bottom} className="b-red" />
      <path d={art.bottomShade} className="b-red-dark" />
      <path d={art.stationsLow} className="b-station" />
      {big ? <path d={art.waterlines} className="b-station" /> : null}
      <path d={art.boot} className="b-boot" />
      <path d={art.keelEnd} className="b-red-deep" />
      {art.faces.map((face, part) => (
        <a
          key={part}
          href={`${basePath}${parts[part].href}`}
          tabIndex={-1}
          className="b-casting"
          data-part={part + 1}
        >
          <path d={art.feet[part]} className="b-red-deep" />
          <path d={face} className="b-red" />
          <text
            x={art.centres[part][0]}
            y={art.centres[part][1]}
            textAnchor="middle"
            className="b-number"
          >
            {part + 1}
          </text>
        </a>
      ))}
      {big ? art.bolts.map((bolt) => <path key={bolt} d={bolt} className="b-bolt" />) : null}
    </>
  );
}

export { tall, wide };
