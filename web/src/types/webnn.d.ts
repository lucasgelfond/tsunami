// Ambient WebNN + ES2025 Float16Array + WebGPU subgroup declarations for Tsunami.

export {};

declare global {
  interface Float16ArrayConstructor {
    readonly prototype: Float16Array;
    readonly BYTES_PER_ELEMENT: number;
    new (length: number): Float16Array;
    new (array: ArrayLike<number> | Iterable<number>): Float16Array;
    new (buffer: ArrayBufferLike, byteOffset?: number, length?: number): Float16Array;
  }

  interface Float16Array extends ArrayBufferView {
    readonly BYTES_PER_ELEMENT: number;
    readonly length: number;
    [index: number]: number;
    fill(value: number, start?: number, end?: number): this;
    set(array: ArrayLike<number>, offset?: number): void;
    slice(start?: number, end?: number): Float16Array;
    subarray(begin?: number, end?: number): Float16Array;
    [Symbol.iterator](): IterableIterator<number>;
  }

  var Float16Array: Float16ArrayConstructor;

  interface GPUAdapterInfo {
    readonly subgroupMinSize?: number;
    readonly subgroupMaxSize?: number;
  }

  type MLOperandDataType =
    | 'float32'
    | 'float16'
    | 'int32'
    | 'uint32'
    | 'int64'
    | 'uint64'
    | 'int8'
    | 'uint8'
    | 'int4'
    | 'uint4';

  interface MLOperandDescriptor {
    dataType: MLOperandDataType;
    shape: number[];
  }

  interface MLTensorDescriptor extends MLOperandDescriptor {
    readable?: boolean;
    writable?: boolean;
    exportableToGPU?: boolean;
  }

  interface MLContextOptions {
    deviceType?: 'cpu' | 'gpu' | 'npu';
    powerPreference?: 'default' | 'high-performance' | 'low-power';
  }

  interface MLOperand {
    readonly dataType: MLOperandDataType;
    readonly shape: readonly number[];
  }

  interface MLTensor {
    readonly dataType: MLOperandDataType;
    readonly shape: readonly number[];
    readonly readable: boolean;
    readonly writable: boolean;
    destroy(): void;
  }

  interface MLGraph {
    destroy(): void;
  }

  interface MLContext {
    createTensor(descriptor: MLTensorDescriptor): Promise<MLTensor>;
    createConstantTensor?(
      descriptor: MLOperandDescriptor,
      inputData: ArrayBufferView | ArrayBuffer,
    ): Promise<MLTensor>;
    writeTensor(tensor: MLTensor, inputData: ArrayBufferView | ArrayBuffer): void;
    readTensor(tensor: MLTensor): Promise<ArrayBuffer>;
    dispatch(
      graph: MLGraph,
      inputs: Record<string, MLTensor>,
      outputs: Record<string, MLTensor>,
    ): void;
    opSupportLimits?(): Record<string, unknown>;
    destroy?(): void;
  }

  interface ML {
    createContext(options?: MLContextOptions): Promise<MLContext>;
  }

  interface MLGraphBuilder {
    input(name: string, descriptor: MLOperandDescriptor): MLOperand;
    constant(descriptor: MLOperandDescriptor, buffer: ArrayBufferView | ArrayBuffer): MLOperand;
    constant(tensor: MLTensor): MLOperand;
    build(outputs: Record<string, MLOperand>): Promise<MLGraph>;

    add(a: MLOperand, b: MLOperand): MLOperand;
    sub(a: MLOperand, b: MLOperand): MLOperand;
    mul(a: MLOperand, b: MLOperand): MLOperand;
    div(a: MLOperand, b: MLOperand): MLOperand;
    pow(a: MLOperand, b: MLOperand): MLOperand;
    sqrt(x: MLOperand): MLOperand;
    exp(x: MLOperand): MLOperand;
    tanh(x: MLOperand): MLOperand;
    sigmoid(x: MLOperand): MLOperand;
    relu(x: MLOperand): MLOperand;
    gelu?(x: MLOperand): MLOperand;
    erf?(x: MLOperand): MLOperand;
    abs(x: MLOperand): MLOperand;
    neg(x: MLOperand): MLOperand;
    cast(x: MLOperand, type: MLOperandDataType): MLOperand;
    clamp(x: MLOperand, options?: { minValue?: number; maxValue?: number }): MLOperand;
    softmax(x: MLOperand, axis: number): MLOperand;
    matmul(a: MLOperand, b: MLOperand): MLOperand;
    conv2d(
      input: MLOperand,
      filter: MLOperand,
      options?: {
        padding?: number[];
        strides?: number[];
        dilations?: number[];
        groups?: number;
        inputLayout?: 'nchw' | 'nhwc';
        filterLayout?: 'oihw' | 'hwio' | 'ohwi' | 'ihwo';
        bias?: MLOperand;
      },
    ): MLOperand;
    dequantizeLinear(
      input: MLOperand,
      scale: MLOperand,
      zeroPoint: MLOperand,
    ): MLOperand;
    reshape(input: MLOperand, newShape: number[]): MLOperand;
    expand(input: MLOperand, newShape: number[]): MLOperand;
    transpose(input: MLOperand, options?: { permutation?: number[] }): MLOperand;
    concat(inputs: MLOperand[], axis: number): MLOperand;
    slice(input: MLOperand, starts: number[], sizes: number[]): MLOperand;
    split(input: MLOperand, splits: number | number[], options?: { axis?: number }): MLOperand[];
    gather(input: MLOperand, indices: MLOperand, options?: { axis?: number }): MLOperand;
    reduceMean(input: MLOperand, options?: { axes?: number[]; keepDimensions?: boolean }): MLOperand;
    reduceMax(input: MLOperand, options?: { axes?: number[]; keepDimensions?: boolean }): MLOperand;
    reduceSum(input: MLOperand, options?: { axes?: number[]; keepDimensions?: boolean }): MLOperand;
    argMax(input: MLOperand, axis: number, options?: { keepDimensions?: boolean; outputDataType?: MLOperandDataType }): MLOperand;
  }

  var MLGraphBuilder: {
    new (context: MLContext): MLGraphBuilder;
    prototype: MLGraphBuilder;
  };

  interface Navigator {
    readonly ml?: ML;
  }
}
