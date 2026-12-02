'use client';

import { Plus, Trash2 } from 'lucide-react';
import { Receipt } from './api';
import { RunDetails } from './studio';

export type IntakeRow = { values: Record<string, string>; quotes: string[]; flags: string[] };
export type IntakeResult = { items: IntakeRow[]; fields: Record<string, string>; warnings: string[]; receipt: Receipt };
export type IntakeDraft = Omit<IntakeResult, 'items'> & { items: (IntakeRow & { id: string })[] };

const visibleFields = ['product', 'quantity', 'unit', 'length', 'grade'];

export function IntakeTable({ draft, onChange }: { draft: IntakeDraft; onChange: (draft: IntakeDraft) => void }) {
  const detailFields = Object.keys(draft.fields).filter(key => !visibleFields.includes(key));

  function update(id: string, values: Partial<IntakeRow>) {
    onChange({ ...draft, items: draft.items.map(item => item.id === id ? { ...item, ...values } : item) });
  }

  function textField(item: IntakeDraft['items'][number], name: string, position: number) {
    return <input aria-label={draft.fields[name] + ' for item ' + (position + 1)} maxLength={600}
      value={item.values[name] ?? ''} onChange={event => update(item.id, { values: { ...item.values, [name]: event.target.value } })}/>;
  }

  return <section className="rfq-intake" aria-label="Review extracted requirements">
    <h3>Review extracted requirements</h3>
    <p>Compare every item with the email. Add anything the draft missed and leave unstated specifications blank.</p>
    {draft.warnings.length > 0 && <ul className="notice" aria-label="Extraction warnings">
      {draft.warnings.map((warning, index) => <li key={index}>{warning}</li>)}
    </ul>}
    <div className="table-wrap">
      <table className="data-table rfq-intake-table">
        <thead><tr>{visibleFields.map(key => <th scope="col" key={key}>{draft.fields[key]}</th>)}
          <th scope="col">Evidence and other fields</th><th scope="col"><span className="sr-only">Remove</span></th></tr></thead>
        <tbody>{draft.items.map((item, index) => <tr key={item.id}>
          {visibleFields.map(name => <td key={name}>{textField(item, name, index)}</td>)}
          <td><details>
            <summary>Item {index + 1} details {item.flags.length > 0 && <span className="badge neutral">Check</span>}</summary>
            {item.flags.length > 0 && <ul>{item.flags.map(flag => <li key={flag}>{flag}</li>)}</ul>}
            <div className="rfq-intake-fields">
              {detailFields.map(name => <label className="label-stack" key={name}>{draft.fields[name]}{textField(item, name, index)}</label>)}
            </div>
            <div className="rfq-intake-quotes">
              {item.quotes.map((quote, quoteIndex) => <div key={quoteIndex}>
                <label className="label-stack">Email quotation {quoteIndex + 1}
                  <textarea rows={3} maxLength={2000} value={quote}
                    onChange={event => update(item.id, { quotes: item.quotes.map((original, current) => current === quoteIndex ? event.target.value : original) })}/>
                </label>
                <button className="button small secondary" type="button"
                  onClick={() => update(item.id, { quotes: item.quotes.filter((_, current) => current !== quoteIndex) })}>Remove quotation {quoteIndex + 1}</button>
              </div>)}
              {item.quotes.length < 4 && <button className="button small secondary" type="button"
                onClick={() => update(item.id, { quotes: [...item.quotes, ''] })}>Add email quotation</button>}
            </div>
          </details></td>
          <td><button className="button small secondary" type="button" aria-label={'Remove item ' + (index + 1)}
            onClick={() => onChange({ ...draft, items: draft.items.filter(row => row.id !== item.id) })}><Trash2 size={15}/></button></td>
        </tr>)}</tbody>
      </table>
    </div>
    <button className="button small secondary" type="button" disabled={draft.items.length >= 10}
      onClick={() => onChange({ ...draft, items: [...draft.items, { id: crypto.randomUUID(), values: {}, quotes: [], flags: [] }] })}>
      <Plus size={15}/> Add item <span>({draft.items.length}/10)</span>
    </button>
    <RunDetails result={{ receipt: draft.receipt }}/>
  </section>;
}
