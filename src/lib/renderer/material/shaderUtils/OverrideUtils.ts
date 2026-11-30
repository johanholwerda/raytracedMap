import WGSLUtils from './WGSLUtils';

export type OverrideType = 'bool' | 'f32' | 'u32' | 'i32' | 'f16';

export type OverrideInfo = {
  name: string;
  //what the pipeline knows the override by: the @id when it has one ("7" for @id(7)), the name otherwise
  key: string;
  //the declared type, or the type of the literal it is initialized with. undefined for an inferred type
  //that depends on an expression
  type: OverrideType | undefined;
  //the default, when it is a literal. without a default the zero value of the type (what PipelineConstants passes with
  //defaultToZero). undefined when the default is an expression
  value: boolean | number | undefined;
  //whether there is a default, so the pipeline doesn't need a value for it
  hasDefault: boolean;
}

export default class OverrideUtils {

  public static getOverrides(shaderCode: string): OverrideInfo[] {
    const overrides: OverrideInfo[] = [];
    shaderCode = WGSLUtils.maskComments(shaderCode);
    const constants = WGSLUtils.getIntegerConstants(shaderCode);

    // Matches WGSL override declarations. The type is optional when there is an initializer, which can be any expression.
    //   "override USE_ALBEDO_MAP: bool = false;"  → (undefined, "USE_ALBEDO_MAP", "bool", "false")
    //   "override WORKGROUP_SIZE_X: u32;"         → (undefined, "WORKGROUP_SIZE_X", "u32", undefined)
    //   "override SCALE = BASE * 2.0;"            → (undefined, "SCALE", undefined, "BASE * 2.0")
    //   "@id(7) override COUNT: u32 = 1u;"        → ("@id(7) ", "COUNT", "u32", "1u")
    // Capture groups: 1=attributes, 2=name, 3=type (optional), 4=initializer (optional)
    const regex = /((?:@\w+(?:\s*\([^()]*\))?\s*)*)\boverride\s+([A-Za-z_]\w*)\s*(?::\s*(\w+)\s*)?(?:=\s*([^;]+))?;/g;

    let match;
    while ((match = regex.exec(shaderCode)) !== null) {
      const [, attributes, name, declaredType, initializer] = match;

      const id = WGSLUtils.getAttributeValue(attributes, 'id', constants);

      const literal = initializer !== undefined ? this.parseLiteral(initializer.trim()) : undefined;
      const type = <OverrideType | undefined>declaredType ?? literal?.type;

      // no default: the zero value of the type, see PipelineConstants
      const value = initializer === undefined ? (type === 'bool' ? false : 0) : literal?.value;

      overrides.push({
        name,
        key: id !== undefined ? String(id) : name,
        type,
        value,
        hasDefault: initializer !== undefined,
      });
    }

    return overrides;
  }

  //the names of the overrides an entry point uses (WGSL's "statically accessed"): in its attributes (workgroup_size) and
  //body, and through what those reach: the functions it calls, the module-scope vars it uses (a workgroup array sized by
  //an override, a private var initialized from one) and the initializers of the overrides. By identifier, so a local
  //named like an override counts as well. undefined when there is no such function
  public static getUsedOverrides(shaderCode: string, entryPoint: string): Set<string> | undefined {
    const masked = WGSLUtils.maskComments(shaderCode);

    //the top-level declarations by name, each with its attributes: an item ends at a ";" or a "}" at depth 0
    const declarations = new Map<string, string>();
    const overrides = new Set<string>();
    const head = /^\s*(?:@\w+\s*(?:\([^()]*(?:\([^()]*\)[^()]*)*\))?\s*)*(fn|override|var|const|struct|alias)\b(?:\s*<[^<>]*>)?\s+([A-Za-z_]\w*)/;
    let start = 0;
    let depth = 0;
    for (let i = 0; i < masked.length; i++) {
      const c = masked[i];
      if (c === '{') depth++;
      else if (c === '}') depth--;
      if ((c === '}' || c === ';') && depth === 0) {
        const text = masked.slice(start, i + 1);
        const match = text.match(head);
        if (match) {
          declarations.set(match[2], text);
          if (match[1] === 'override') overrides.add(match[2]);
        }
        start = i + 1;
      }
    }

    const entry = declarations.get(entryPoint);
    if (entry === undefined) return undefined;
    const used = new Set<string>();
    const visited = new Set<string>([entryPoint]);
    const queue = [entry];
    while (queue.length) {
      for (const [identifier] of queue.pop()!.matchAll(/\b[A-Za-z_]\w*/g)) {
        if (visited.has(identifier)) continue;
        const declaration = declarations.get(identifier);
        if (declaration === undefined) continue;
        visited.add(identifier);
        if (overrides.has(identifier)) used.add(identifier);
        queue.push(declaration);
      }
    }
    return used;
  }

  //"true", "1.5", "1e+3", "2u", "0x2Au", "-3i", ... → the value and the type it implies. undefined for an expression
  private static parseLiteral(literal: string): { value: boolean | number, type: OverrideType } | undefined {
    if (literal === 'true' || literal === 'false') {
      return {value: literal === 'true', type: 'bool'};
    }

    const hex = literal.match(/^(-?)0[xX]([0-9a-fA-F]+)([iu]?)$/);
    if (hex) {
      return {value: parseInt(hex[1] + hex[2], 16), type: hex[3] === 'u' ? 'u32' : 'i32'};
    }

    const decimal = literal.match(/^-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?([iufh]?)$/);
    if (decimal) {
      const suffix = decimal[1];
      const isFloat = suffix === 'f' || suffix === 'h' || /[.eE]/.test(literal);
      const type: OverrideType = suffix === 'u' ? 'u32' : suffix === 'h' ? 'f16' : isFloat ? 'f32' : 'i32';
      return {value: parseFloat(literal), type};
    }

    return undefined;
  }
}

//the values of the overrides of one shader module. Every stage gets the ones it uses, see valuesFor
export class PipelineConstants {
  private overridesByName: Map<string, OverrideInfo> = new Map();
  private readonly shaderCode: string;
  //per entry point the keys of the overrides it uses, undefined when it wasn't found (it then gets them all)
  private usedKeys: Map<string, Set<string> | undefined> = new Map();
  //what the pipeline is created with, keyed by OverrideInfo.key: the values that were set (and with defaultToZero the
  //overrides without a default). the others are left out, so the shader computes them (e.g. "override SCALE = BASE * 2.0;")
  //(a bool is passed as 1 / 0)
  public readonly values: Record<string, number> = {};

  //defaultToZero: overrides without a default start at 0 / false, so the pipeline can be created before they are set.
  //without it the pipeline fails until they are set, so a forgotten count is a validation error instead of 0
  public constructor(shaderCode: string, defaultToZero: boolean) {
    this.shaderCode = shaderCode;
    for (const override of OverrideUtils.getOverrides(shaderCode)) {
      this.overridesByName.set(override.name, override);
      if (!override.hasDefault && defaultToZero) {
        this.values[override.key] = Number(override.value);
      }
    }
  }

  public has(name: string): boolean {
    return this.overridesByName.has(name);
  }

  //the value that was set, or else the default. undefined when the default is an expression, or when there is no default
  //and it was not set (without defaultToZero), so that setting it to 0 / false is a change
  public get(name: string): boolean | number | undefined {
    const override = this.overridesByName.get(name);
    if (!override) return undefined;
    if (!Object.hasOwn(this.values, override.key)) return override.hasDefault ? override.value : undefined;
    const value = this.values[override.key];
    return override.type === 'bool' ? value !== 0 : value;
  }

  //returns whether the value changed. setting the value it already has (also the default when it was not set) is no change
  public set(name: string, value: boolean | number): boolean {
    const override = this.overridesByName.get(name);
    if (!override || Number(this.get(name)) === Number(value)) return false;
    if (override.hasDefault && Number(override.value) === Number(value)) {
      //back to the default: left out again, so the values (and the key) are the same as before it was set
      delete this.values[override.key];
    } else {
      this.values[override.key] = Number(value);
    }
    return true;
  }

  //the values for the stage of one entry point: only the overrides it uses. The WebGPU spec lets a stage take the others
  //too, but WebKit of Safari 26 (iOS 26.6) doesn't: with a constant for an override the stage doesn't use, its Metal
  //library fails ("Compute library failed creation", "Vertex library failed creation" when the vertex stage gets the
  //ones of the fragment stage). Newer WebKit (iOS 27.2) and Chrome take them
  public valuesFor(entryPoint: string): Record<string, number> {
    if (!this.usedKeys.has(entryPoint)) {
      const used = OverrideUtils.getUsedOverrides(this.shaderCode, entryPoint);
      this.usedKeys.set(entryPoint, used && new Set([...used].map(name => this.overridesByName.get(name)!.key)));
    }
    const keys = this.usedKeys.get(entryPoint);
    if (!keys) return this.values;
    const values: Record<string, number> = {};
    for (const key in this.values) {
      if (keys.has(key)) values[key] = this.values[key];
    }
    return values;
  }

  //identifies the values, e.g. to cache pipelines by: the same values give the same key, whatever order they were set in
  public get key(): string {
    return Object.keys(this.values).sort().map(key => `${key}=${this.values[key]}`).join(',');
  }

  public get names(): string[] {
    return Array.from(this.overridesByName.keys());
  }
}
